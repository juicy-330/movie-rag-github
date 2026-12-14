# -*- coding: utf-8 -*-
"""增量库抓取：人工种子 → 豆瓣片名建议 → 条目详情 → data/movies_incremental.json。

合规声明
--------
1. 仅用于课程作品的数据补充与本地检索演示，不用于商业用途；
2. 默认每条间隔 3–5 秒随机抖动，属于低频访问；
3. 抓取结果仅供本地索引使用，**不得公开分发**；
4. 不绕过登录、付费或验证码机制。接口返回限流标记（subject_ip_rate_limit / 1309）
   时立即熔断落盘，冷却后可用 --force/续跑 继续，脚本绝不硬扛；
5. 只抓取回答问题所需的最小字段，不做全站爬取。数据来源与快照日期写入 manifest，
   页面与回答中如实标注。

豆瓣没有面向公众的开放电影 API 文档；本脚本使用的移动端接口与现有
scripts/fetch_genres.py 相同，属非官方接口，许可风险见 README 与方案文档。

用法
----
    python scripts/fetch_new_movies.py                    # 按种子抓取（续跑，跳过已完成）
    python scripts/fetch_new_movies.py --limit 10         # 只抓前 10 条（调试）
    python scripts/fetch_new_movies.py --force            # 忽略 checkpoint 重新抓

产物
----
    data/movies_incremental.json                 增量数据（{snapshot_at, data: [...]}）
    data/movies_incremental.manifest.json        快照口径与字段缺失统计
    .cache/incremental/checkpoint.json           断点续爬状态
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SEED = ROOT / "data" / "incremental_seed.txt"
DEFAULT_OUT = ROOT / "data" / "movies_incremental.json"
DEFAULT_MANIFEST = ROOT / "data" / "movies_incremental.manifest.json"
DEFAULT_CACHE = ROOT / ".cache" / "incremental"

SUGGEST_API = "https://movie.douban.com/j/subject_suggest?q={query}"
SEARCH_API = "https://m.douban.com/rexxar/api/v2/search?q={query}&count=5&sort=R&type=movie"
DETAIL_API = "https://m.douban.com/rexxar/api/v2/movie/{mid}"
# 豆瓣榜单合集接口：一次请求拿 25–50 个候选条目（含 id/title/year/rating），
# 比逐条搜索省一个数量级的请求，特别适合"新片/热映"覆盖（实测 2026-12-08）
COLLECTION_APIS = {
    "movie_showing": "https://m.douban.com/rexxar/api/v2/subject_collection/movie_showing/items?start=0&count=50",
    "movie_real_time_hotest": "https://m.douban.com/rexxar/api/v2/subject_collection/movie_real_time_hotest/items?start=0&count=50",
    "movie_weekly_best": "https://m.douban.com/rexxar/api/v2/subject_collection/movie_weekly_best/items?start=0&count=50",
}
SUBJECT_RE = re.compile(r"/subject/(\d+)")
MAX_ATTEMPTS = 3
RETRY_STATUS = {403, 429, 500, 502, 503, 504}
# 实测：整段 IP 被限流时接口返回 HTTP 400 + JSON {"msg": "subject_ip_rate_limit", "code": 1309}
RATE_LIMIT_MARKERS = ("subject_ip_rate_limit", "1309")

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (iPhone; CPU iPhone OS 17_0 like Mac OS X) "
        "AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.0 Mobile/15E148 Safari/604.1"
    ),
    "Accept": "application/json",
    "Accept-Language": "zh-CN,zh;q=0.9",
}

# 实测：suggest/search 接口被静默限流时不报错，直接返回 []；此时回退或等待冷却
SEARCH_HEADERS = dict(HEADERS, Referer="https://m.douban.com/search/")


def _headers_for(mid: str) -> dict:
    return dict(HEADERS, Referer=f"https://m.douban.com/movie/subject/{mid}/")


def _now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def load_seeds(path: Path) -> list[str]:
    seeds: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            seeds.append(line)
    # 去重保序
    return list(dict.fromkeys(seeds))


def load_checkpoint(path: Path) -> dict:
    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except json.JSONDecodeError:
            pass
    return {"resolved": {}, "records": {}, "failed": {}, "skipped_top250": []}


def save_checkpoint(path: Path, checkpoint: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(checkpoint, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def existing_main_ids(main_path: Path) -> set[str]:
    """主库已收录的 subject id，增量入库前先去重，防止同一影片两边出现。"""
    try:
        payload = json.loads(main_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return set()
    ids: set[str] = set()
    for row in payload if isinstance(payload, list) else []:
        url = str(row.get("url") or "")
        match = SUBJECT_RE.search(url)
        if match:
            ids.add(match.group(1))
    return ids


def resolve_seed(session: requests.Session, seed: str, log) -> tuple[str | None, str]:
    """把一条种子解析成豆瓣 subject_id。返回 (id 或 None, 说明)。

    解析顺序：URL/ID 直取 → 移动端搜索接口（rexxar search，返回结构化 subjects，
    实测更耐受低频访问，作主解析器）→ 片名建议接口（轻量但易被静默限流，作回退）。
    """
    direct = SUBJECT_RE.search(seed)
    if direct:
        return direct.group(1), "URL 直取"
    if seed.isdigit():
        return seed, "ID 直取"

    # 1) 移动端搜索接口（结构化 subjects，target_type=movie）
    try:
        resp = session.get(SEARCH_API.format(query=seed), headers=SEARCH_HEADERS, timeout=25)
    except requests.RequestException as exc:
        log(f"      [resolve] {seed} 搜索请求异常：{type(exc).__name__}，尝试 suggest 回退")
        resp = None
    if resp is not None and resp.status_code == 200:
        try:
            payload = resp.json()
        except ValueError:
            payload = {}
        items = (payload.get("subjects") or {}).get("items") or []
        for item in items:
            target = item.get("target") or {}
            if str(item.get("target_type")) == "movie" and target.get("id"):
                title = target.get("title") or seed
                return str(target["id"]), f"search 命中《{title}》"
    elif resp is not None and any(marker in resp.text for marker in RATE_LIMIT_MARKERS):
        return "RATE_LIMIT", "搜索接口命中限流"

    # 2) 片名建议接口（回退；被静默限流时返回空列表）
    try:
        resp = session.get(SUGGEST_API.format(query=seed), headers=HEADERS, timeout=25)
        if resp.status_code == 200:
            candidates = resp.json()
            if isinstance(candidates, list):
                for item in candidates:
                    if str(item.get("type")) == "movie" and item.get("id"):
                        return str(item["id"]), f"suggest 命中《{item.get('title')}》"
        elif any(marker in resp.text for marker in RATE_LIMIT_MARKERS):
            return "RATE_LIMIT", "suggest 命中限流"
    except requests.RequestException:
        pass
    return None, "两个解析接口均无电影候选（可能是电视剧或条目不存在）"


def fetch_detail(session: requests.Session, mid: str, log) -> dict | str:
    """抓取条目详情。返回 dict 或 'RATE_LIMIT'。"""
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            resp = session.get(DETAIL_API.format(mid=mid), headers=_headers_for(mid), timeout=25)
        except requests.RequestException as exc:
            log(f"      [retry {attempt}] {mid} 请求异常：{type(exc).__name__}")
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


def to_record(detail: dict, mid: str, fetched_at: str) -> dict | None:
    """把豆瓣详情裁剪为增量库记录；豆瓣没给的字段一律留空，绝不推测填充。"""
    if detail.get("_error"):
        return None
    rating = detail.get("rating") or {}
    value = rating.get("value")
    count = rating.get("count")
    try:
        value = float(value) if value is not None else None
        count = int(count) if count is not None else None
    except (TypeError, ValueError):
        value, count = None, None
    if value is not None and value <= 0:
        value = None
    if count is not None and count <= 0:
        count = None

    year_raw = str(detail.get("year") or "").strip()
    year: int | None
    try:
        year = int(year_raw[:4]) if year_raw else None
    except ValueError:
        year = None

    title = str(detail.get("title") or "").strip()
    original_title = str(detail.get("original_title") or "").strip()
    directors = "、".join(
        str(d.get("name") or "").strip() for d in detail.get("directors") or [] if d.get("name")
    )

    return {
        "source": "douban_subject",
        "source_id": mid,
        "title": title,
        "original_title": original_title if original_title and original_title != title else "",
        "url": str(detail.get("url") or f"https://movie.douban.com/subject/{mid}/"),
        "director": directors,
        "score": f"{value:.1f}" if value is not None else "",
        "comment_count": f"{count}人评价" if count is not None else "",
        "summary": re.sub(r"\s+", " ", str(detail.get("intro") or "")).strip(),
        "genres": [str(g).strip() for g in detail.get("genres") or [] if str(g).strip()],
        "year": year,
        "countries": [str(c).strip() for c in detail.get("countries") or [] if str(c).strip()],
        "durations": [str(d).strip() for d in detail.get("durations") or [] if str(d).strip()],
        "rating_scheme": "douban",
        "rank_scope": None,
        "is_top250": False,
        "fetched_at": fetched_at,
    }


def candidate_record(meta: dict, mid: str, fetched_at: str) -> dict:
    """榜单合集元数据兜底记录：详情抓取失败但榜单里有 id/title/year/rating 时使用。

    仍然只用榜单里实际存在的字段，intro/director/genres 留空，不做推测填充。
    """
    value = meta.get("rating")
    try:
        value = float(value) if value is not None else None
    except (TypeError, ValueError):
        value = None
    year_raw = str(meta.get("year") or "").strip()
    try:
        year = int(year_raw[:4]) if year_raw else None
    except ValueError:
        year = None
    return {
        "source": "douban_subject",
        "source_id": mid,
        "title": str(meta.get("title") or "").strip(),
        "original_title": "",
        "url": f"https://movie.douban.com/subject/{mid}/",
        "director": "",
        "score": f"{value:.1f}" if value and value > 0 else "",
        "comment_count": "",
        "summary": "",
        "genres": [],
        "year": year,
        "countries": [],
        "durations": [],
        "rating_scheme": "douban",
        "rank_scope": None,
        "is_top250": False,
        "fetched_at": fetched_at,
        "detail_failed": True,
    }


def collect_candidates(session: requests.Session, checkpoint: dict, log) -> dict[str, dict]:
    """从榜单合集接口收集候选条目（一次请求 = 最多 50 个候选）。结果缓存进 checkpoint。"""
    candidates = checkpoint.get("candidates") or {}
    if candidates:
        return candidates
    for key, api in COLLECTION_APIS.items():
        try:
            resp = session.get(api, headers=dict(HEADERS, Referer="https://m.douban.com/movie/"), timeout=25)
        except requests.RequestException as exc:
            log(f"[list ] {key} 请求异常：{type(exc).__name__}")
            continue
        if resp.status_code != 200:
            log(f"[list ] {key} HTTP {resp.status_code}")
            continue
        try:
            payload = resp.json()
        except ValueError:
            log(f"[list ] {key} 响应不是 JSON")
            continue
        items = payload.get("subject_collection_items") or []
        added = 0
        for item in items:
            if str(item.get("type")) != "movie" or not item.get("id"):
                continue
            mid = str(item["id"])
            if mid not in candidates:
                candidates[mid] = {
                    "title": item.get("title"),
                    "year": item.get("year"),
                    "rating": (item.get("rating") or {}).get("value"),
                    "from": key,
                }
                added += 1
        log(f"[list ] {key}：{len(items)} 项，新增候选 {added}")
        time.sleep(1.5)
    checkpoint["candidates"] = candidates
    return candidates


def field_missing_stats(records: list[dict]) -> dict[str, int]:
    return {
        "rating": sum(1 for r in records if not r.get("score")),
        "summary": sum(1 for r in records if not r.get("summary")),
        "genres": sum(1 for r in records if not r.get("genres")),
        "year": sum(1 for r in records if not r.get("year")),
        "directors": sum(1 for r in records if not r.get("director")),
        "countries": sum(1 for r in records if not r.get("countries")),
    }


def write_outputs(out_path: Path, manifest_path: Path, records: list[dict], extra: dict) -> None:
    snapshot_at = _now_iso()
    payload = {
        "snapshot_at": snapshot_at,
        "source": "豆瓣移动端条目接口（非官方公开 API）",
        "rank_scope": None,
        "data": records,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, out_path)

    manifest = {
        "snapshot_at": snapshot_at,
        "source_endpoint": "movie.douban.com/j/subject_suggest + m.douban.com/rexxar/api/v2/movie/{id}",
        "rows": len(records),
        "requested": extra.get("requested"),
        "failed": extra.get("failed", {}),
        "skipped_top250": extra.get("skipped_top250", []),
        "fields_missing": field_missing_stats(records),
        "data_sha256": _sha256(out_path),
        "seed_sha256": extra.get("seed_sha256"),
        "note": "人工种子快照，非实时全量；评分与排名口径以豆瓣为准；仅本地课程演示，不公开分发",
    }
    tmp2 = manifest_path.with_suffix(".tmp")
    tmp2.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp2, manifest_path)


def main() -> int:
    parser = argparse.ArgumentParser(description="抓取豆瓣非榜单条目，构建增量库数据")
    parser.add_argument("--seed", default=str(DEFAULT_SEED), help="种子文件（片名/URL/ID，一行一个）")
    parser.add_argument("--out", default=str(DEFAULT_OUT), help="输出 JSON 路径")
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST), help="manifest 输出路径")
    parser.add_argument("--main-data", default=str(ROOT / "data" / "movies.json"), help="主库数据（用于去重）")
    parser.add_argument("--from-list", action="store_true",
                        help="同时从榜单合集接口（热映/实时热门/口碑榜）收集候选条目，一次请求得多个候选")
    parser.add_argument("--limit", type=int, default=0, help="本次最多新抓多少条（0 = 不限）")
    parser.add_argument("--interval", type=float, default=3.0, help="请求基础间隔秒数（实际加 0–2s 抖动）")
    parser.add_argument("--max-waits", type=int, default=0,
                        help="命中限流时自动冷却续跑的次数上限（0 = 命中即熔断退出）")
    parser.add_argument("--wait-seconds", type=float, default=600.0, help="每次冷却等待秒数")
    parser.add_argument("--force", action="store_true", help="忽略 checkpoint 重新抓取")
    args = parser.parse_args()

    seed_path = Path(args.seed)
    out_path = Path(args.out)
    manifest_path = Path(args.manifest)
    if not seed_path.exists():
        print(f"[error] 种子文件不存在：{seed_path}")
        return 1

    seeds = load_seeds(seed_path)
    main_ids = existing_main_ids(Path(args.main_data))
    checkpoint = load_checkpoint(DEFAULT_CACHE / "checkpoint.json")
    if args.force:
        checkpoint = {"resolved": {}, "records": {}, "failed": {}, "skipped_top250": []}

    log = lambda msg: print(msg, flush=True)
    log(f"[seed] {len(seeds)} 条种子 ← {seed_path}")
    log(f"[main] 主库已收录 {len(main_ids)} 个 subject id（用于去重）")

    session = requests.Session()
    records: dict[str, dict] = dict(checkpoint.get("records") or {})
    failed: dict[str, str] = dict(checkpoint.get("failed") or {})
    skipped_top250: list[str] = list(checkpoint.get("skipped_top250") or [])
    resolved: dict[str, str] = dict(checkpoint.get("resolved") or {})
    candidates: dict[str, dict] = {}

    def save_cp() -> None:
        checkpoint.update(resolved=resolved, records=records, failed=failed,
                          skipped_top250=skipped_top250, candidates=candidates)
        save_checkpoint(DEFAULT_CACHE / "checkpoint.json", checkpoint)

    fetched_new = 0
    rate_limited = False
    waits = 0

    # ---------- 候选池 ----------
    todo_ids: dict[str, str] = {}  # subject_id → 来源说明（seed 文本或 list:xxx）

    if args.from_list:
        candidates = collect_candidates(session, checkpoint, log)
        for mid, meta in candidates.items():
            if mid not in records and mid not in main_ids:
                todo_ids.setdefault(mid, f"list:{meta.get('from')}")
        log(f"[list ] 候选池 {len(candidates)} 个，其中待抓详情 {len(todo_ids)} 个")

    # ---------- 种子解析（搜索接口有静默限流，连续 3 次空结果就停，避免浪费请求） ----------
    empty_streak = 0
    for seed in seeds:
        cached = resolved.get(seed)
        if cached and (cached in records or cached in main_ids):
            continue
        if args.limit and fetched_new >= args.limit:
            log(f"[limit] 已新抓 {fetched_new} 条，按 --limit 停止")
            break
        mid, how = resolve_seed(session, seed, log)
        if mid == "RATE_LIMIT":
            log("[stop] 解析接口命中限流，熔断落盘，冷却后重新运行即可续跑")
            rate_limited = True
            break
        if mid is None:
            empty_streak += 1
            failed[seed] = how
            log(f"[fail] {seed}：{how}")
            if empty_streak >= 3:
                log("[stop ] 解析接口疑似被静默限流（连续空结果），跳过剩余种子解析；"
                    "冷却后重新运行可续跑，或使用 --from-list 走榜单候选池")
                break
            save_cp()
            continue
        empty_streak = 0
        if mid in main_ids:
            skipped_top250.append(f"{seed} → {mid}（已在主库 Top250）")
            resolved[seed] = mid
            log(f"[skip] {seed} → {mid}：已是主库条目")
        else:
            resolved[seed] = mid
            todo_ids.setdefault(mid, seed)
            log(f"[ok]   {seed} → subject {mid}（{how}）")
        save_cp()

    # ---------- 详情抓取（限流自动冷却续跑） ----------
    pending = list(todo_ids.items())
    log(f"\n[fetch] 待抓详情 {len(pending)} 条")
    i = 0
    while i < len(pending):
        mid, origin = pending[i]
        if args.limit and fetched_new >= args.limit:
            log(f"[limit] 已新抓 {fetched_new} 条，按 --limit 停止")
            break
        detail = fetch_detail(session, mid, log)
        if detail == "RATE_LIMIT":
            if waits < args.max_waits:
                waits += 1
                log(f"[cool ] 命中限流，第 {waits}/{args.max_waits} 次冷却 {args.wait_seconds:.0f}s 后续跑")
                save_cp()
                time.sleep(args.wait_seconds)
                continue  # 重试同一部，不前进
            log("[stop ] 冷却次数用尽，熔断落盘；稍后重新运行可续跑")
            rate_limited = True
            break

        record = to_record(detail, mid, _now_iso())
        if record is None or not record.get("title"):
            reason = (detail or {}).get("_error", "详情字段缺失") if isinstance(detail, dict) else "未知"
            if origin.startswith("list:") and mid in candidates:
                records[mid] = candidate_record(candidates[mid], mid, _now_iso())
                log(f"[meta] {mid} 详情失败（{reason}），用榜单元数据兜底（无简介）")
            else:
                failed[origin] = f"{mid}: {reason}"
                log(f"[fail] {origin} → {mid}：{reason}")
        elif any("Top250" in str(h.get("title") or "") for h in detail.get("honor_infos") or []):
            skipped_top250.append(f"{origin} → {mid}（详情含 Top250 荣誉，归主库）")
            log(f"[skip] {mid}：详情含 Top250 荣誉")
        else:
            records[mid] = record
            fetched_new += 1
            log(f"[ok]   《{record['title']}》({record.get('year')}) 评分 {record.get('score') or '缺失'}")

        i += 1
        save_cp()
        if not rate_limited:
            time.sleep(args.interval + random.uniform(0.0, 2.0))

    # ---------- 落盘 ----------
    final_records = sorted(
        records.values(),
        key=lambda r: (-(r.get("year") or 0), r.get("title") or ""),
    )
    write_outputs(out_path, manifest_path, final_records, {
        "requested": len(seeds),
        "failed": failed,
        "skipped_top250": skipped_top250,
        "seed_sha256": _sha256(seed_path),
    })
    log(f"\n[done] 增量库 {len(final_records)} 条 → {out_path}")
    log(f"       manifest → {manifest_path}")
    log(f"       本次新抓 {fetched_new} 条；失败 {len(failed)}；跳过(主库) {len(skipped_top250)}"
        + ("；中途限流熔断（可稍后续跑）" if rate_limited else ""))
    return 2 if rate_limited else 0


if __name__ == "__main__":
    raise SystemExit(main())
