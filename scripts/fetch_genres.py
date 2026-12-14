# -*- coding: utf-8 -*-
"""抓取豆瓣 Top250 条目的类型与年份（课程作品专用，低频访问）。

合规声明
--------
1. 仅用于课程作品的数据补充与本地检索演示，不用于商业用途；
2. 默认每条间隔 2–3 秒随机抖动，属于低频访问；
3. 抓取结果仅供本地索引使用，**不得公开分发**；
4. 不绕过登录、付费或验证码机制。桌面条目页若返回反爬挑战页，本脚本不会去
   破解挑战，而是改用同一豆瓣 subject id 的移动端公开数据接口，并在报告中
   如实说明数据来源。

用法
----
    python scripts/fetch_genres.py                # 续爬（跳过已成功条目）
    python scripts/fetch_genres.py --force        # 忽略 checkpoint 重新抓
    python scripts/fetch_genres.py --limit 10     # 只抓前 10 条（调试）

产物（均不进入交付包）
----------------------
    .cache/genres/checkpoint.json     断点续爬状态
    .cache/genres/raw/<subject_id>.json  原始响应，供离线重解析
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
DEFAULT_DATA = ROOT / "data" / "movies.json"
DEFAULT_CACHE = ROOT / ".cache" / "genres"
API_TEMPLATE = "https://m.douban.com/rexxar/api/v2/movie/{mid}"
REFERER_TEMPLATE = "https://m.douban.com/movie/subject/{mid}/"
SUBJECT_RE = re.compile(r"/subject/(\d+)")
MAX_ATTEMPTS = 3
RETRY_STATUS = {403, 429, 500, 502, 503, 504}
# 实测：整段 IP 被限流时接口返回 HTTP 400 + JSON
#   {"msg": "subject_ip_rate_limit", "code": 1309, ...}
# 这不是单条数据问题，也不是永久封禁，冷却一段时间后可继续，因此单独识别。
RATE_LIMIT_MARKERS = ("subject_ip_rate_limit", "1309")

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (iPhone; CPU iPhone OS 17_0 like Mac OS X) "
        "AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.0 Mobile/15E148 Safari/604.1"
    ),
    "Accept": "application/json",
    "Accept-Language": "zh-CN,zh;q=0.9",
}


def load_checkpoint(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return payload if isinstance(payload, dict) else {}


def save_checkpoint(path: Path, payload: dict[str, dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def subject_id(url: str) -> str | None:
    match = SUBJECT_RE.search(url or "")
    return match.group(1) if match else None


def _is_rate_limited(resp: requests.Response) -> bool:
    """识别 IP 限流：HTTP 429，或 400/403 且响应体含 subject_ip_rate_limit。"""
    if resp.status_code == 429:
        return True
    if resp.status_code in (400, 403):
        body = resp.text or ""
        return any(marker in body for marker in RATE_LIMIT_MARKERS)
    return False


def fetch_one(
    session: requests.Session, mid: str, timeout: float, cooldown: float
) -> tuple[bytes, dict, int, str, bool]:
    """返回 (原始字节, JSON, 尝试次数, 失败原因, 是否全程被限流)。失败时字节/JSON 为空。"""
    url = API_TEMPLATE.format(mid=mid)
    headers = {**HEADERS, "Referer": REFERER_TEMPLATE.format(mid=mid)}
    reason = ""
    rate_limited = False
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            resp = session.get(url, headers=headers, timeout=timeout)
        except requests.RequestException as exc:
            reason = f"网络错误：{exc.__class__.__name__}"
            rate_limited = False
        else:
            content_type = resp.headers.get("Content-Type", "")
            if resp.status_code == 200 and "json" in content_type:
                try:
                    data = resp.json()
                except ValueError:
                    reason = "返回的不是合法 JSON"
                else:
                    if isinstance(data, dict) and data.get("id"):
                        return resp.content, data, attempt, "", False
                    reason = "JSON 缺少 id 字段"
            elif resp.status_code == 404:
                return b"", {}, attempt, "HTTP 404（条目不存在或无权限）", False
            elif _is_rate_limited(resp):
                reason = "限流（subject_ip_rate_limit）"
                rate_limited = True
                # 限流需要分钟级冷却，普通退避没用
                if attempt < MAX_ATTEMPTS:
                    wait = cooldown * attempt
                    print(
                        f"      被限流，等待 {wait:.0f}s 后重试（{attempt}/{MAX_ATTEMPTS - 1}）",
                        flush=True,
                    )
                    time.sleep(wait)
                    continue
                return b"", {}, attempt, reason, True
            else:
                reason = f"HTTP {resp.status_code}"
                if resp.status_code not in RETRY_STATUS:
                    return b"", {}, attempt, reason, False
        if attempt < MAX_ATTEMPTS:
            backoff = 2 ** attempt + random.uniform(0, 0.8)
            print(f"      重试 {attempt}/{MAX_ATTEMPTS - 1}：{reason}，等待 {backoff:.1f}s", flush=True)
            time.sleep(backoff)
    return b"", {}, MAX_ATTEMPTS, reason, rate_limited


def main() -> int:
    parser = argparse.ArgumentParser(description="抓取豆瓣 Top250 的类型与年份（课程作品，低频访问）")
    parser.add_argument("--data", default=str(DEFAULT_DATA))
    parser.add_argument("--cache", default=str(DEFAULT_CACHE))
    parser.add_argument("--delay-min", type=float, default=2.0)
    parser.add_argument("--delay-max", type=float, default=3.0)
    parser.add_argument("--timeout", type=float, default=20.0)
    parser.add_argument(
        "--cooldown", type=float, default=60.0, help="被限流后的冷却基数（秒），按尝试次数递增"
    )
    parser.add_argument(
        "--max-consecutive-limit",
        type=int,
        default=3,
        help="连续多少条都处于限流状态就停止（避免硬扛被封）",
    )
    parser.add_argument("--limit", type=int, default=0, help="只抓前 N 条待抓条目，0 表示全部")
    parser.add_argument(
        "--ids", default="", help="只抓指定 subject id（逗号分隔），用于限流后定向补齐"
    )
    parser.add_argument("--force", action="store_true", help="忽略 checkpoint，重新抓取")
    args = parser.parse_args()

    data_path = Path(args.data)
    cache_dir = Path(args.cache)
    raw_dir = cache_dir / "raw"
    checkpoint_path = cache_dir / "checkpoint.json"
    raw_dir.mkdir(parents=True, exist_ok=True)

    movies = json.loads(data_path.read_text(encoding="utf-8"))
    if not isinstance(movies, list):
        print("data/movies.json 不是列表结构", file=sys.stderr)
        return 2

    checkpoint = {} if args.force else load_checkpoint(checkpoint_path)
    done_before = sum(1 for v in checkpoint.values() if v.get("status") == "ok")
    pending = []
    for movie in movies:
        mid = subject_id(movie.get("url", ""))
        if not mid:
            checkpoint[f"rank-{movie.get('rank')}"] = {
                "status": "failed", "reason": "url 中没有 subject id",
                "title": movie.get("title", ""), "attempts": 0,
            }
            continue
        if checkpoint.get(mid, {}).get("status") == "ok":
            continue
        pending.append((movie, mid))
    if args.ids:
        wanted = {item.strip() for item in args.ids.split(",") if item.strip()}
        pending = [(movie, mid) for movie, mid in pending if mid in wanted]
    if args.limit:
        pending = pending[: args.limit]

    print(f"总条目 {len(movies)}，已完成 {done_before}，本次待抓 {len(pending)}")
    session = requests.Session()
    started = time.time()
    ok = failed = 0
    consecutive_limit = 0
    stopped_early = False

    for index, (movie, mid) in enumerate(pending, start=1):
        title = movie.get("title", "")
        raw, data, attempts, reason, limited = fetch_one(
            session, mid, args.timeout, args.cooldown
        )
        if data:
            consecutive_limit = 0
            target = raw_dir / f"{mid}.json"
            target.write_bytes(raw)
            checkpoint[mid] = {
                "status": "ok",
                "title": title,
                "file": str(target.relative_to(cache_dir)),
                "source": "rexxar_api",
                "genres": data.get("genres") or [],
                "year": data.get("year"),
                "attempts": attempts,
                "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            }
            ok += 1
            print(f"[{index}/{len(pending)}] ok  {title} -> {data.get('genres')} / {data.get('year')}", flush=True)
        else:
            consecutive_limit = consecutive_limit + 1 if limited else 0
            checkpoint[mid] = {
                "status": "failed",
                "title": title,
                "reason": reason,
                "attempts": attempts,
                "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            }
            failed += 1
            print(f"[{index}/{len(pending)}] FAIL {title} -> {reason}", flush=True)
        save_checkpoint(checkpoint_path, checkpoint)

        if args.max_consecutive_limit and consecutive_limit >= args.max_consecutive_limit:
            stopped_early = True
            print(
                f"\n连续 {consecutive_limit} 条都处于限流状态，停止本次抓取。"
                f"IP 冷却后可再次运行续爬（已成功的会跳过）。",
                flush=True,
            )
            break

        if index < len(pending):
            time.sleep(random.uniform(args.delay_min, args.delay_max))

    elapsed = time.time() - started
    total_ok = sum(1 for v in checkpoint.values() if v.get("status") == "ok")
    total_failed = sum(1 for v in checkpoint.values() if v.get("status") == "failed")
    print(f"\n完成：本次成功 {ok}，失败 {failed}，耗时 {elapsed:.1f}s")
    print(f"checkpoint 累计：成功 {total_ok}，失败 {total_failed} -> {checkpoint_path}")
    print("原始响应目录（不进入交付包）：", raw_dir)
    return 0 if failed == 0 and not stopped_early else 1


if __name__ == "__main__":
    raise SystemExit(main())
