"""生成层：调用 OpenAI 兼容的 /chat/completions 接口。

默认对接 DeepSeek（https://api.deepseek.com，模型 deepseek-chat），
通过 MOVIERAG_BASE_URL / MOVIERAG_MODEL 可以指向任意 OpenAI 兼容服务。
不引入 openai SDK：一次 HTTP POST 足够，少一个依赖、少一层版本耦合。

容错设计（只负责"传输与参数"，内容级校验仍归 guardrails）：
- 401/403/402 属于配置或账户问题，重试没有意义 → 立即抛可读错误，不进入降级链；
- 带 response_format 的请求失败 → 去掉 response_format 重试 → 再退到自然语言兜底；
- 进程内按 (base_url, model) 记录探测状态：单个请求失败只降级当次，**连续 2 次**
  失败才锁定降级模式；偶发 500 不会让整个进程从此锁死在降级模式；
- 锁定后仍可显式重试第 1 级（retry_original=True），成功则清除锁定、恢复 structured；
- 探测历史只留在内存，默认不写进 warnings；debug 开关打开时才输出；
- 所有错误都带 HTTP 状态码与接口返回的 code/message/request_id，便于定位。
"""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field
from typing import Any

import requests

from .config import Settings

RETRYABLE_STATUS = {429, 500, 502, 503, 504}
MAX_NETWORK_RETRIES = 2
_REQUEST_ID_RE = re.compile(r"request_id[:\s]+([0-9a-zA-Z\-]+)")

# 三种生成模式，按"约束由强到弱"排序。
STRUCTURED_MODE = "structured"          # response_format 由服务端强制
PROMPT_ONLY_MODE = "prompt_only"        # 无 response_format，仅靠提示词要求 JSON
TEXT_FALLBACK_MODE = "text_fallback"    # 无结构化参数，允许模型直接自然语言作答
_MODE_ORDER = (STRUCTURED_MODE, PROMPT_ONLY_MODE, TEXT_FALLBACK_MODE)

# 连续失败达到该次数才锁定降级模式；单次失败只影响当次请求。
LOCK_AFTER_FAILURES = 2
PROBE_HISTORY_LIMIT = 5


@dataclass
class _CapabilityState:
    """某个 (base_url, model) 的进程内探测状态，不落盘。"""

    locked: str | None = None                       # 已锁定的最低可用模式
    fails: dict[str, int] = field(default_factory=dict)  # 各模式连续失败次数
    history: list[str] = field(default_factory=list)     # 最近若干次第 1 级探测结果


# 同一进程内共享：key=(base_url, model)。进程重启后状态自然清空，重新探测。
_CAPABILITY_STATE: dict[tuple[str, str], _CapabilityState] = {}

AUTH_HINT = (
    "API Key 无效或没有权限（HTTP {status}）。请检查：\n"
    "  1) PowerShell 中 $env:DEEPSEEK_API_KEY 是否已设置且无多余空格/引号；\n"
    "  2) Key 是否已在 https://platform.deepseek.com/api_keys 失效或被删除；\n"
    "  3) 是否误把其他厂商的 Key 配给了 DeepSeek 接口。"
)
BALANCE_HINT = (
    "账户余额不足（HTTP 402）。请前往 https://platform.deepseek.com/top_up 充值后重试；"
    "这不是代码问题，重试无效。"
)


class MissingAPIKeyError(RuntimeError):
    """未配置 API Key 时抛出，便于调用方区分"配置问题"和"调用失败"。"""


class GenerationError(RuntimeError):
    """接口返回异常或网络失败。"""


class AuthError(GenerationError):
    """401/403：Key 无效或无权限，不重试。"""


class BalanceError(GenerationError):
    """402：余额不足，不重试。"""


class APIError:
    """一次 HTTP 失败的诊断信息。"""

    def __init__(self, status: int, body: str) -> None:
        self.status = status
        self.body = body
        payload: dict[str, Any] = {}
        try:
            parsed = json.loads(body)
            payload = parsed.get("error", parsed) if isinstance(parsed, dict) else {}
        except (ValueError, AttributeError):
            payload = {}
        self.code = str(payload.get("code") or payload.get("type") or "") if isinstance(payload, dict) else ""
        self.message = str(payload.get("message") or "") if isinstance(payload, dict) else ""
        match = _REQUEST_ID_RE.search(body)
        self.request_id = match.group(1) if match else ""

    def describe(self) -> str:
        parts = [f"HTTP {self.status}"]
        if self.code:
            parts.append(f"code={self.code}")
        if self.message:
            parts.append(f"message={self.message[:200]}")
        if self.request_id:
            parts.append(f"request_id={self.request_id}")
        return "，".join(parts)


def raise_for_status(error: APIError) -> None:
    """把 HTTP 失败转成可读异常；鉴权/余额直接给出行动建议。"""
    detail = error.describe()
    if error.status in (401, 403):
        raise AuthError(AUTH_HINT.format(status=error.status) + f"\n诊断信息：{detail}")
    if error.status == 402:
        raise BalanceError(BALANCE_HINT + f"\n诊断信息：{detail}")
    raise GenerationError(f"生成接口返回 {detail}；原始响应：{error.body[:300]}")


class ChatClient:
    def __init__(
        self,
        settings: Settings,
        session: requests.Session | None = None,
        debug: bool = False,
    ) -> None:
        self.base_url = settings.base_url.rstrip("/")
        self.model = settings.chat_model
        self.api_key = settings.api_key
        self.temperature = settings.temperature
        self.timeout = settings.timeout
        self._session = session or requests.Session()
        self.warnings: list[str] = []
        # 最近一次成功调用实际使用的模式，供 guardrails 区分"服务端强制 JSON"与"模型自愿输出 JSON"。
        self.last_mode: str = ""
        # 探测历史默认不下发，仅在 debug（或 MOVIERAG_DEBUG_CAPABILITY=1）时写进 warnings。
        self.debug = debug or os.getenv("MOVIERAG_DEBUG_CAPABILITY", "").lower() in {"1", "true", "yes", "on"}

    @property
    def _state(self) -> _CapabilityState:
        return _CAPABILITY_STATE.setdefault((self.base_url, self.model), _CapabilityState())

    def capability_snapshot(self) -> dict[str, Any]:
        """调试用：查看当前进程对该接口/模型的探测状态（不落盘）。"""
        state = self._state
        return {
            "locked_mode": state.locked,
            "consecutive_fails": {k: v for k, v in state.fails.items() if v},
            "probe_history": list(state.history),
        }

    @property
    def endpoint(self) -> str:
        return f"{self.base_url}/chat/completions"

    def build_payload(
        self,
        messages: list[dict[str, str]],
        temperature: float | None = None,
        response_format: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """构造请求体；单独抽出来便于打印核对与自检。"""
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature if temperature is None else temperature,
            "stream": False,
        }
        if response_format:
            payload["response_format"] = response_format
        return payload

    def complete(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float | None = None,
        response_format: dict[str, Any] | None = None,
        retry_original: bool = False,
    ) -> str:
        """调用接口，失败时按"结构化 → 去 response_format → 自然语言兜底"降级。

        retry_original=True：忽略已锁定的降级模式，强制从第 1 级重新探测；
        若第 1 级成功则清除锁定并恢复 structured（用于偶发 500 后的显式恢复）。
        """
        self.last_mode = ""
        if not self.api_key:
            raise MissingAPIKeyError(
                "未检测到 DEEPSEEK_API_KEY。请先设置环境变量后再调用生成链路，"
                "或改用仅检索模式（engine.retrieve）验证召回效果。"
            )
        if response_format is None:
            self.last_mode = PROMPT_ONLY_MODE
            return self._send(messages, temperature, None, MAX_NETWORK_RETRIES)

        return self._with_fallback(messages, temperature, response_format, retry_original)

    def _with_fallback(
        self,
        messages: list[dict[str, str]],
        temperature: float | None,
        response_format: dict[str, Any],
        retry_original: bool = False,
    ) -> str:
        """三级降级链。鉴权/余额错误在任何一级都直接抛出，不重试。

        锁定规则：只有更严格的级别**连续失败 2 次**才锁定降级模式；
        单次失败只影响当次请求，不写缓存。
        """
        state = self._state
        locked_before = state.locked
        start = 0 if retry_original else (
            _MODE_ORDER.index(locked_before) if locked_before else 0
        )
        probed_original = start == 0

        stages = [
            (STRUCTURED_MODE, "结构化输出（response_format 由服务端强制）",
             response_format, temperature, 0, messages),
            (PROMPT_ONLY_MODE, "仅提示词约束（去掉 response_format）",
             None, temperature, 0, messages),
            (
                TEXT_FALLBACK_MODE,
                "自然语言兜底（无结构化参数，无法输出 JSON 时直接作答）",
                None,
                0.0,
                2,
                list(messages)
                + [{"role": "user", "content": "如果无法输出 JSON，请直接用自然中文回答，不要输出 JSON。"}],
            ),
        ]

        failure_details: list[str] = []
        last_error: GenerationError | None = None
        for index, (mode, label, fmt, temp, retries, msgs) in enumerate(stages, start=1):
            if index - 1 < start:  # 已锁定更低模式，跳过更严格的级别
                continue
            try:
                text = self._send(msgs, temp, fmt, retries)
            except (AuthError, BalanceError):
                raise
            except GenerationError as exc:
                state.fails[mode] = state.fails.get(mode, 0) + 1
                failure_details.append(f"第{index}级（{label}）失败：{exc}")
                last_error = exc
                continue

            self.last_mode = mode
            state.fails[mode] = 0
            for weaker in _MODE_ORDER[index:]:
                state.fails[weaker] = 0
            if probed_original:
                self._record_probe(state, "success" if mode == STRUCTURED_MODE else "fail")

            event = self._update_lock(state, mode, index, locked_before, retry_original)
            self._emit_warnings(event, failure_details, mode, index, label)
            if self.debug:
                self._emit_debug(state)
            return text

        if probed_original:
            self._record_probe(state, "fail")
        if self.debug:
            self._emit_debug(state)
        detail = "；".join(failure_details) or "未知错误"
        raise GenerationError(f"三级降级均失败。{detail}") from last_error

    def _update_lock(
        self,
        state: _CapabilityState,
        mode: str,
        index: int,
        locked_before: str | None,
        retry_original: bool,
    ) -> str:
        """根据本次结果更新锁定状态，返回事件名：recovered / locked / advanced / none。"""
        if retry_original and mode == STRUCTURED_MODE:
            if locked_before is not None:
                state.locked = None
                state.fails.clear()
                return "recovered"
            return "none"
        if state.locked is None:
            stricter = _MODE_ORDER[: index - 1]
            if any(state.fails.get(m, 0) >= LOCK_AFTER_FAILURES for m in stricter):
                state.locked = mode
                return "locked"
            return "none"
        locked_index = _MODE_ORDER.index(state.locked)
        if index - 1 > locked_index and state.fails.get(state.locked, 0) >= LOCK_AFTER_FAILURES:
            state.locked = mode
            return "advanced"
        return "none"

    def _emit_warnings(
        self,
        event: str,
        failure_details: list[str],
        mode: str,
        index: int,
        label: str,
    ) -> None:
        if event == "recovered":
            self.warnings.append(
                "[fallback] 显式重试第1级（response_format）成功，已清除降级锁定，恢复 structured 模式"
            )
        elif event in ("locked", "advanced"):
            last_fail = failure_details[-1] if failure_details else "无失败记录"
            verb = "已锁定降级模式" if event == "locked" else "已继续降级锁定为"
            self.warnings.append(
                f"[fallback] 连续 {LOCK_AFTER_FAILURES} 次失败（最后一次：{last_fail}），"
                f"{verb} {mode}；后续调用将直接使用该模式"
            )
        elif index > 1 and failure_details:
            self.warnings.append(
                f"[fallback] {'；'.join(failure_details)}；本请求已临时降级到第{index}级（{label}）；"
                f"连续失败未达 {LOCK_AFTER_FAILURES} 次，不写缓存，下次仍会尝试第1级"
            )

    @staticmethod
    def _record_probe(state: _CapabilityState, result: str) -> None:
        state.history.append(result)
        if len(state.history) > PROBE_HISTORY_LIMIT:
            del state.history[:-PROBE_HISTORY_LIMIT]

    def _emit_debug(self, state: _CapabilityState) -> None:
        if not state.history:
            return
        recent = "/".join(state.history[-PROBE_HISTORY_LIMIT:])
        fails = {k: v for k, v in state.fails.items() if v}
        self.warnings.append(
            f"[debug] 最近{min(len(state.history), PROBE_HISTORY_LIMIT)}次第1级探测：{recent}；"
            f"锁定={state.locked or '无'}；连续失败={fails or '无'}"
        )

    def _send(
        self,
        messages: list[dict[str, str]],
        temperature: float | None,
        response_format: dict[str, Any] | None,
        network_retries: int,
    ) -> str:
        payload = self.build_payload(messages, temperature, response_format)
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        response = None
        for attempt in range(network_retries + 1):
            try:
                response = self._session.post(
                    self.endpoint,
                    headers=headers,
                    data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                    timeout=self.timeout,
                )
            except requests.RequestException as exc:
                if attempt < network_retries:
                    time.sleep(2**attempt)
                    continue
                raise GenerationError(f"请求 {self.endpoint} 失败：{exc}") from exc

            if response.status_code in RETRYABLE_STATUS and attempt < network_retries:
                time.sleep(2**attempt)
                continue
            break

        if response is None:
            raise GenerationError(f"请求 {self.endpoint} 无响应")
        if response.status_code != 200:
            raise_for_status(APIError(response.status_code, response.text))

        try:
            data = response.json()
            content = data["choices"][0]["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise GenerationError(f"无法解析生成接口响应：{response.text[:300]}") from exc
        return (content or "").strip()

    def chat(self, system: str, user: str) -> str:
        """便捷入口：直接用 system/user 两段文本调用。"""
        return self.complete(
            [{"role": "system", "content": system}, {"role": "user", "content": user}]
        )
