# -*- coding: utf-8 -*-
"""为 data/movies.json 的 250 条补充 original_title：按 subject id 抓豆瓣条目详情。

合规与限流处理沿用项目已验证方式（fetch_genres.py / fetch_new_movies.py）：
- 只用移动端条目接口按 id 精确抓取，不做全站爬取；每条间隔 3–5 秒随机抖动；
- 显式限流（subject_ip_rate_limit / 1309）→ 冷却后自动续跑（--max-waits），绝不硬扛；
- checkpoint 断点续爬；原子写盘；
- 豆瓣没给 original_title、或 original_title 与中文 title 相同（无独立外文原名）→ 记 null，
  与"抓取失败"分开统计，落盘 data/original_titles_missing.json。

用法：
    python scripts/fetch_original_titles.py            # 全量（续跑）
    python scripts/fetch_original_titles.py --limit 20 # 调试
产物：
    .cache/original_titles/checkpoint.json   断点
    data/original_titles.json                {fetched_at, data: {id: original_title|null, ...}}
    data/original_titles_missing.json        未获取清单（原因分类）
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DETAIL_API = "https://m.douban.com/rexxar/api/v2/movie/{mid}"
RATE_LIMIT_MARKERS = ("subject_ip_rate_limit", "1309")
MAX_ATTEMPTS = 3
RETRY_STATUS = {403, 429, 500, 502, 503, 504}

CACHE_DIR = ROOT / ".cache" / "original_titles"
OUT_PATH = ROOT / "data" / "original_titles.json"
MISSING_PATH = ROOT / "data" / "original_titles_missing.json"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (iPhone; CPU iPhone OS 17_0 like Mac OS X) "
        "AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.0 Mobile/15E148 Safari/604.1"
    ),
    "Accept": "application/json",
    "Accept-Language": "zh-CN,zh;q=0.9",
    "Referer": "https://m.douban.com/movie/",
}


def load_main_subjects() -> list[tuple[str, str]]:
    import re as _re
    payload = json.loads((ROOT / "data" / "movies.json").read_text(encoding="utf-8"))
    rows = payload.get("data") if isinstance(payload, dict) else payload
    out: list[tuple[str, str]] = []
    for row in rows:
        match = _re.search(r"/subject/(\d+)", str(row.get("url") or ""))
        title = str(row.get("title") or "")
        if match:
            out.append((match.group(1), title))
        else:
            out.append((f"no-id::{title}", title))
    return out


def fetch_detail(session: requests.Session, mid: str, log) -> dict | str:
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            resp = session.get(DETAIL_API.format(mid=mid), headers=HEADERS, timeout=25)
        except requests.RequestException as exc:
            log(f"      [retry {attempt}] {mid} 异常 {type(exc).__name__}")
            time.sleep(5 * attempt)
            continue
        if resp.status_code == 200:
            try:
                return resp.json()
            except ValueError:
                return {"_error": "响应不是 JSON"}
        if any(marker in resp.text for marker in RATE_LIMIT_MARKERS):
            return "RATE_LIMIT"
        if resp.status_code in RETRY_STATUS:
            log(f"      [retry {attempt}] {mid} HTTP {resp.status_code}")
            time.sleep(5 * attempt)
            continue
        return {"_error": f"HTTP {resp.status_code}"}
    return {"_error": "重试次数用尽"}


def save_checkpoint(cp: dict) -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tmp = CACHE_DIR / "checkpoint.json.tmp"
    tmp.write_text(json.dumps(cp, ensure_ascii=False), encoding="utf-8")
    tmp.replace(CACHE_DIR / "checkpoint.json")


def write_outputs(subjects: list[tuple[str, str]], results: dict[str, dict]) -> None:
    # 未处理条目按“未抓取（中断）”并入清单，保证 missing 统计覆盖全集 250 条
    for mid, title in subjects:
        if mid not in results:
            reason = "无 subject id" if mid.startswith("no-id::") else "未抓取（中断）"
            results[mid] = {"title": title, "original_title": None, "reason": reason}

    fetched = {mid: info["original_title"] for mid, info in results.items() if not mid.startswith("no-id::")}
    payload = {
        "fetched_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "source": "m.douban.com/rexxar/api/v2/movie/{id} 的 original_title 字段，未做任何翻译或音译",
        "data": fetched,
    }
    tmp = OUT_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(OUT_PATH)

    missing = [info for info in results.values() if info["original_title"] is None]
    by_reason: dict[str, int] = {}
    for info in missing:
        by_reason[info["reason"]] = by_reason.get(info["reason"], 0) + 1
    doc = {
        "fetched_at": payload["fetched_at"],
        "total": len(results),
        "obtained": len(results) - len(missing),
        "missing": len(missing),
        "by_reason": by_reason,
        "items": missing,
    }
    tmp2 = MISSING_PATH.with_suffix(".json.tmp")
    tmp2.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp2.replace(MISSING_PATH)


def main() -> int:
    parser = argparse.ArgumentParser(description="抓取主库 250 条的 original_title")
    parser.add_argument("--limit", type=int, default=0, help="本次最多新抓多少条（0=不限）")
    parser.add_argument("--interval", type=float, default=3.0)
    parser.add_argument("--max-waits", type=int, default=2, help="限流自动冷却次数上限")
    parser.add_argument("--wait-seconds", type=float, default=600.0)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    log = lambda msg: print(msg, flush=True)
    subjects = load_main_subjects()
    log(f"[main] 主库 {len(subjects)} 条")

    cp = {"results": {}}
    if (CACHE_DIR / "checkpoint.json").exists() and not args.force:
        try:
            cp = json.loads((CACHE_DIR / "checkpoint.json").read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            cp = {"results": {}}
    results: dict[str, dict] = dict(cp.get("results") or {})
    # 旧版本 bug 曾把“未抓取（中断）”占位写进 checkpoint，这里剔除以恢复续跑语义
    for mid in [m for m, info in results.items() if info.get("reason") == "未抓取（中断）"]:
        results.pop(mid, None)

    pending = [(mid, title) for mid, title in subjects if mid not in results and not mid.startswith("no-id::")]
    for mid, title in subjects:
        if mid.startswith("no-id::"):
            results[mid] = {"title": title, "original_title": None, "reason": "无 subject id"}
    log(f"[plan] 已有 {len(subjects) - len(pending)} 条，待抓 {len(pending)} 条")

    session = requests.Session()
    fetched_new = 0
    waits = 0
    rate_limited = False
    i = 0
    while i < len(pending):
        if args.limit and fetched_new >= args.limit:
            log(f"[limit] 达到 --limit {args.limit}")
            break
        mid, title = pending[i]
        detail = fetch_detail(session, mid, log)
        if detail == "RATE_LIMIT":
            if waits < args.max_waits:
                waits += 1
                log(f"[cool ] 限流，第 {waits}/{args.max_waits} 次冷却 {args.wait_seconds:.0f}s 后续跑")
                cp["results"] = results
                save_checkpoint(cp)
                time.sleep(args.wait_seconds)
                continue
            log("[stop ] 冷却次数用尽，熔断落盘")
            rate_limited = True
            break
        if isinstance(detail, dict) and detail.get("_error"):
            results[mid] = {"title": title, "original_title": None, "reason": f"抓取失败：{detail['_error']}"}
            log(f"[fail] {mid} {title}: {detail['_error']}")
        else:
            raw = str(detail.get("original_title") or "").strip()
            raw_title = str(detail.get("title") or "").strip()
            if not raw:
                results[mid] = {"title": title, "original_title": None, "reason": "豆瓣未提供 original_title"}
                log(f"[null] {mid} {title}: 接口无该字段")
            elif raw == raw_title or raw == title:
                results[mid] = {"title": title, "original_title": None, "reason": "无独立外文原名（与中文片名相同）"}
                log(f"[null] {mid} {title}: 原名与片名相同")
            else:
                results[mid] = {"title": title, "original_title": raw, "reason": None}
                fetched_new += 1
                log(f"[ok]   {mid} {title} → {raw}")
        i += 1
        cp["results"] = results
        save_checkpoint(cp)
        time.sleep(args.interval + random.uniform(0.0, 2.0))

    for mid, title in subjects:
        if mid.startswith("no-id::"):
            results.setdefault(mid, {"title": title, "original_title": None, "reason": "无 subject id"})
    write_outputs(subjects, results)
    cp["results"] = results
    save_checkpoint(cp)
    log(f"\n[done] 已获取 {sum(1 for v in results.values() if v['original_title'])} / {len(subjects)}"
        + ("；中途限流熔断（可续跑）" if rate_limited else ""))
    return 2 if rate_limited else 0


if __name__ == "__main__":
    raise SystemExit(main())
