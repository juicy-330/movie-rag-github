"""最小 API 诊断脚本：只读环境变量，逐步定位生成链路卡在哪一步。

用法（在项目根目录、已激活 .venv 的 PowerShell 中）：
    python scripts/diagnose_api.py
    python scripts/diagnose_api.py --model deepseek-chat --base-url https://api.deepseek.com

它会打印实际请求的 base_url / model（Key 打码），然后依次尝试：
    A. 不使用 response_format（纯文本）
    B. 使用 response_format={"type":"json_object"}
每种模式打印 HTTP 状态码与响应体前 300 字符。脚本不会打印完整 Key，也不会写入任何文件。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import requests  # noqa: E402

from movie_rag.config import load_settings  # noqa: E402

PROMPT = "请只输出一个 json 对象，形如 {\"ok\": true}，不要任何解释。"


def mask(key: str) -> str:
    if not key:
        return "（未设置）"
    if len(key) <= 8:
        return key[:2] + "*" * (len(key) - 2)
    return f"{key[:4]}{'*' * 6}{key[-4:]}"


def attempt(session: requests.Session, url: str, headers: dict, payload: dict, label: str) -> None:
    print(f"\n--- {label} ---")
    print("payload 字段:", ", ".join(sorted(payload)))
    if "response_format" in payload:
        print("response_format:", json.dumps(payload["response_format"], ensure_ascii=False))
    try:
        resp = session.post(url, headers=headers, data=json.dumps(payload).encode("utf-8"), timeout=60)
    except requests.RequestException as exc:
        print("请求异常:", exc)
        return
    print("HTTP 状态码:", resp.status_code)
    print("响应体前 300 字符:", resp.text[:300])


def main() -> int:
    parser = argparse.ArgumentParser(description="DeepSeek / OpenAI 兼容接口最小诊断")
    parser.add_argument("--base-url", help="默认取 MOVIERAG_BASE_URL 或 https://api.deepseek.com")
    parser.add_argument("--model", help="默认取 MOVIERAG_MODEL 或 deepseek-chat")
    args = parser.parse_args()

    settings = load_settings()
    base_url = (args.base_url or settings.base_url).rstrip("/")
    model = args.model or settings.chat_model
    key = settings.api_key or ""

    print("=" * 70)
    print("base_url :", base_url)
    print("endpoint :", f"{base_url}/chat/completions")
    print("model    :", model)
    print("API Key  :", mask(key))
    print("来源     :", "DEEPSEEK_API_KEY" if os.getenv("DEEPSEEK_API_KEY") else
          ("OPENAI_API_KEY" if os.getenv("OPENAI_API_KEY") else "未找到"))
    print("=" * 70)

    if not key:
        print("未检测到 API Key，无法发起请求。请先在当前 PowerShell 设置：")
        print('  $env:DEEPSEEK_API_KEY="sk-..."')
        return 1

    session = requests.Session()
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    url = f"{base_url}/chat/completions"
    messages = [{"role": "user", "content": PROMPT}]

    attempt(session, url, headers,
            {"model": model, "messages": messages, "temperature": 0.2, "stream": False},
            "A. 不带 response_format")
    attempt(session, url, headers,
            {"model": model, "messages": messages, "temperature": 0.2, "stream": False,
             "response_format": {"type": "json_object"}},
            "B. 带 response_format=json_object")

    print("\n判读建议：")
    print("  仅 B 失败 → 问题在 response_format 或提示词缺少 json 字样；")
    print("  A、B 都 401/403 → Key 无效或无权限；都 402 → 余额不足；都 5xx → 服务端故障，稍后重试。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
