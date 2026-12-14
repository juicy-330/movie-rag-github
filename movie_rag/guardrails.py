"""护栏层：四字段 JSON 契约、结构/引用校验、一次错误回执重试、降级与指标。
网络/限流由 generator 退避重试；本模块只处理格式与引用问题。
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import Any, Sequence

ANSWER_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "answer": {"type": "string"},
        "used_sources": {"type": "array", "items": {"type": "integer", "minimum": 1}},
        "refused": {"type": "boolean"},
        "reason": {"type": "string"},
    },
    "required": ["answer", "used_sources", "refused", "reason"],
    "additionalProperties": False,
}
ANSWER_FIELDS = tuple(ANSWER_SCHEMA["required"])
TITLE_SIM_THRESHOLD = 0.8
_FENCE_RE = re.compile(r"```(?:json)?", re.IGNORECASE)
_CITE_RE = re.compile(r"\[(\d+)\]")
_TITLE_RE = re.compile(r"《([^》]{1,40})》")


@dataclass
class GuardResult:
    answer: str = ""
    used_sources: list[int] = field(default_factory=list)
    refused: bool = False
    reason: str = ""
    raw: str = ""
    format_ok: bool = False
    attempts: int = 0
    citation_valid: bool = True
    invalid_citations: list[int] = field(default_factory=list)
    uncited_claims: list[dict[str, Any]] = field(default_factory=list)
    # format_ok 只表示"输出符合四字段 JSON 契约"，不代表服务端强制过结构化。
    # structured=False 时格式合规来自模型自愿输出，两者不能混为一谈。
    structured: bool = False
    format_source: str = ""
    warnings: list[str] = field(default_factory=list)


def response_format_for(base_url: str, model: str) -> dict[str, Any]:
    """DeepSeek 只支持 json_object；其他兼容服务尽量开严格 json_schema。"""
    if "deepseek" in base_url.lower() or "deepseek" in model.lower():
        return {"type": "json_object"}
    return {"type": "json_schema", "json_schema": {"name": "movie_answer", "strict": True, "schema": ANSWER_SCHEMA}}


def strip_code_fence(text: str) -> str:
    return _FENCE_RE.sub("", text or "").strip().strip("`").strip()


def parse_json(text: str) -> tuple[dict[str, Any] | None, str]:
    """容忍 ```json 包裹与前后废话，返回 (对象, 错误说明)。"""
    body = strip_code_fence(text)
    if not body:
        return None, "输出为空"
    try:
        payload = json.loads(body)
    except json.JSONDecodeError:
        start, end = body.find("{"), body.rfind("}")
        if start == -1 or end <= start:
            return None, "输出中找不到 JSON 对象"
        try:
            payload = json.loads(body[start : end + 1])
        except json.JSONDecodeError as exc:
            return None, f"JSON 语法错误：{exc.msg}（第 {exc.pos} 字符）"
    if not isinstance(payload, dict):
        return None, f"顶层应为 JSON 对象，实际为 {type(payload).__name__}"
    return payload, ""


def validate_payload(payload: dict[str, Any], source_count: int) -> tuple[list[str], list[int]]:
    """返回 (结构错误, 正文中越界的引用编号)；结构错误才会触发降级。"""
    errors: list[str] = []
    extra, missing = set(payload) - set(ANSWER_FIELDS), set(ANSWER_FIELDS) - set(payload)
    if extra:
        errors.append(f"多余字段：{sorted(extra)}")
    if missing:
        errors.append(f"缺少字段：{sorted(missing)}")
    answer, used, refused, reason = (payload.get(k) for k in ANSWER_FIELDS)
    if not isinstance(answer, str):
        errors.append("answer 必须是字符串")
    if not isinstance(refused, bool):
        errors.append("refused 必须是布尔值")
    if not isinstance(reason, str):
        errors.append("reason 必须是字符串")
    used_ok = isinstance(used, list) and not any(isinstance(x, bool) or not isinstance(x, int) for x in used)
    if not used_ok:
        errors.append("used_sources 必须是整数数组")
        used = []
    if [n for n in used if not 1 <= n <= source_count]:
        errors.append(f"used_sources 越界：{[n for n in used if not 1 <= n <= source_count]}（可用范围 1..{source_count}）")
    if refused is True and used:
        errors.append("refused=true 时 used_sources 必须为空")
    if refused is False and used_ok and not used:
        errors.append("refused=false 时 used_sources 不能为空（每个结论都要有来源）")
    if refused is False and isinstance(answer, str) and not answer.strip():
        errors.append("refused=false 时 answer 不能为空")
    invalid = sorted(n for n in {int(x) for x in _CITE_RE.findall(answer or "")} if not 1 <= n <= source_count)
    return errors, invalid


def find_uncited_claims(answer: str, used_sources: Sequence[int], titles: Sequence[str]) -> list[dict[str, Any]]:
    """答案提到片名（含《》片段相似度 ≥0.8）却没列入 used_sources → 未引用主张。"""
    used, claims = set(used_sources), []
    for index, title in enumerate(titles, start=1):
        name = title.strip()
        if not name or index in used:
            continue
        mentioned = name in answer or any(
            SequenceMatcher(None, seg, name).ratio() >= TITLE_SIM_THRESHOLD for seg in _TITLE_RE.findall(answer)
        )
        if mentioned:
            claims.append({"source_index": index, "title": title})
    return claims


def _receipt(errors: Sequence[str], invalid: Sequence[int], source_count: int) -> str:
    lines = ["上一次输出未通过校验："] + [f"- {e}" for e in errors]
    if invalid:
        lines.append(f"- 答案中的引用编号越界：{list(invalid)}；可用编号只有 1..{source_count}")
    return "\n".join(lines + [
        "",
        "请重新输出：只输出一个 JSON 对象，不要代码块、不要任何解释文字；",
        "字段只能是 answer、used_sources、refused、reason（additionalProperties=false）；",
        f"used_sources 只能用 1..{source_count} 的整数；资料不足时 refused=true 且 used_sources 为空。",
    ])


def _finish(payload: dict[str, Any], raw: str, attempts: int, titles: Sequence[str], mode: str) -> GuardResult:
    answer = payload["answer"].strip()
    used = list(dict.fromkeys(int(x) for x in payload["used_sources"]))
    _, invalid = validate_payload(payload, len(titles))
    result = GuardResult(
        answer=answer, used_sources=used, refused=bool(payload["refused"]),
        reason=str(payload["reason"]).strip(), raw=raw, format_ok=True, attempts=attempts,
        citation_valid=not invalid, invalid_citations=invalid,
        uncited_claims=find_uncited_claims(answer, used, titles),
        structured=(mode == "structured"), format_source=mode,
    )
    if invalid:
        result.warnings.append(f"[citation] 答案引用编号越界 {invalid}（可用 1..{len(titles)}），已保留原文未做删除")
    return result


def run_guarded(
    client: Any,
    messages: list[dict[str, str]],
    sources: Sequence[dict[str, Any]],
    retry_original: bool = False,
) -> GuardResult:
    """调用模型 → 校验 → 失败则一次错误回执重试 → 仍失败降级（不抛格式异常）。

    retry_original=True 传给第一次调用：忽略已锁定的降级模式，显式重试第 1 级；
    成功则由 generator 清除锁定并恢复 structured。
    """
    titles = [str(s.get("title", "")) for s in sources]
    fmt = response_format_for(client.base_url, client.model)
    first_call: dict[str, Any] = {"response_format": fmt}
    if retry_original:
        first_call["retry_original"] = True
    raw = client.complete(messages, **first_call)
    mode = getattr(client, "last_mode", "")
    payload, error = parse_json(raw)
    errors, invalid = validate_payload(payload, len(titles)) if payload else ([], [])
    if error:
        errors = [error]
    if not errors and not invalid:
        return _finish(payload, raw, 1, titles, mode)

    raw2 = client.complete(
        list(messages) + [
            {"role": "assistant", "content": raw},
            {"role": "user", "content": _receipt(errors, invalid, len(titles))},
        ],
        temperature=0.0, response_format=fmt,
    )
    mode2 = getattr(client, "last_mode", "")
    payload2, error2 = parse_json(raw2)
    errors2, invalid2 = validate_payload(payload2, len(titles)) if payload2 else ([], [])
    if error2:
        errors2 = [error2]
    if not errors2:
        result = _finish(payload2, raw2, 2, titles, mode2)
        result.warnings.append(
            f"[format] 首次输出未通过校验（{'；'.join(errors or [f'引用越界 {invalid}'])}），已通过一次错误回执重试修复"
        )
        return result
    return GuardResult(
        answer=strip_code_fence(raw2), reason="格式校验失败，已降级为原始文本", raw=raw2,
        attempts=2, citation_valid=False, invalid_citations=invalid2, format_source=mode2,
        warnings=[f"[format] 两次输出均未通过校验（{'；'.join(errors2)}），已降级为原始文本"],
    )


def compute_metrics(results: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """护栏指标；分母只算真正调用过模型（generated=True）的问题。

    format_ok_rate 只回答"输出是否符合 JSON 契约"，不区分是谁保证了格式；
    另用两个口径不同的指标拆开，避免把"服务端强制"和"模型自愿"混为一谈：
      - structured_output_rate：分母是全部生成问题，表示有多少回答真的被 response_format 强制；
      - voluntary_json_rate：分母是"未受结构化约束"的回答，表示其中模型自愿输出合法 JSON 的比例。
    """
    gen = [r for r in results if r.get("generated")]
    n = len(gen)
    if not n:
        return {"generated": 0, "format_ok_rate": None, "structured_output_rate": None,
                "voluntary_json_rate": None, "retry_recovery_rate": None,
                "citation_valid_rate": None, "unsupported_claim_rate": None}
    retried = [r for r in gen if int(r.get("attempts", 1)) > 1]
    structured = [r for r in gen if r.get("format_source") == "structured"]
    unconstrained = [r for r in gen if r.get("format_source") in ("prompt_only", "text_fallback")]
    return {
        "generated": n,
        "format_ok_rate": round(sum(1 for r in gen if r.get("format_ok")) / n, 4),
        "structured_output_rate": round(sum(1 for r in structured if r.get("format_ok")) / n, 4),
        "voluntary_json_rate": (
            round(sum(1 for r in unconstrained if r.get("format_ok")) / len(unconstrained), 4)
            if unconstrained else None
        ),
        "retry_recovery_rate": round(sum(1 for r in retried if r.get("format_ok")) / len(retried), 4) if retried else None,
        "citation_valid_rate": round(sum(1 for r in gen if r.get("citation_valid")) / n, 4),
        "unsupported_claim_rate": round(sum(1 for r in gen if r.get("uncited_claims")) / n, 4),
        "retried": len(retried),
    }
