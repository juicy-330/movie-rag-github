# -*- coding: utf-8 -*-
"""离线重解析缓存的豆瓣条目数据，提取类型与年份（不联网、不推测）。

支持两种原始缓存：
1) 移动端公开数据接口返回的 JSON（字段 genres / year）；
2) 桌面条目页 HTML（<span property="v:genre"> 与 <span class="year">）。

缺失或解析失败一律留空并写入失败名单，绝不根据片名/短评推测类型或年份。

用法：
    python scripts/parse_cached_genres.py
"""

from __future__ import annotations

import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "movies.json"
CACHE_DIR = ROOT / ".cache" / "genres"
RAW_DIR = CACHE_DIR / "raw"
CHECKPOINT_PATH = CACHE_DIR / "checkpoint.json"
OUTPUT_PATH = ROOT / "data" / "genres.json"
FAILED_PATH = ROOT / "data" / "genres_failed.json"

SUBJECT_RE = re.compile(r"/subject/(\d+)")
GENRE_SPAN_RE = re.compile(r'<span[^>]*property="v:genre"[^>]*>([^<]+)</span>', re.IGNORECASE)
YEAR_SPAN_RE = re.compile(r'<span[^>]*class="year"[^>]*>\s*\(?(\d{4})\)?\s*</span>', re.IGNORECASE)


def subject_id(url: str) -> str | None:
    match = SUBJECT_RE.search(url or "")
    return match.group(1) if match else None


def clean_genres(values) -> list[str]:
    if not isinstance(values, (list, tuple)):
        return []
    seen: list[str] = []
    for value in values:
        text = str(value).strip()
        if text and text not in seen:
            seen.append(text)
    return seen


def valid_year(value) -> int | None:
    try:
        year = int(str(value)[:4])
    except (TypeError, ValueError):
        return None
    return year if 1880 <= year <= 2100 else None


def parse_json_file(path: Path) -> tuple[list[str], int | None, str]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return [], None, f"缓存 JSON 无法读取：{exc.__class__.__name__}"
    if not isinstance(data, dict):
        return [], None, "缓存 JSON 顶层不是对象"
    genres = clean_genres(data.get("genres"))
    if not genres:
        return [], None, "接口返回中没有 genres 字段或为空"
    return genres, valid_year(data.get("year")), ""


def parse_html_file(path: Path) -> tuple[list[str], int | None, str]:
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        return [], None, f"缓存 HTML 无法读取：{exc.__class__.__name__}"
    genres = clean_genres(GENRE_SPAN_RE.findall(text))
    if not genres:
        return [], None, "HTML 中没有 property=\"v:genre\"（可能是反爬挑战页）"
    years = YEAR_SPAN_RE.findall(text)
    return genres, valid_year(years[0]) if years else None, ""


def load_checkpoint() -> dict[str, dict]:
    if not CHECKPOINT_PATH.exists():
        return {}
    try:
        payload = json.loads(CHECKPOINT_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return payload if isinstance(payload, dict) else {}


def main() -> int:
    if not DATA_PATH.exists():
        print(f"找不到数据文件：{DATA_PATH}", file=sys.stderr)
        return 2
    movies = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    checkpoint = load_checkpoint()

    items: dict[str, dict] = {}
    failed: list[dict] = []
    year_missing: list[dict] = []

    for movie in movies:
        mid = subject_id(movie.get("url", ""))
        base = {"rank": movie.get("rank"), "title": movie.get("title", ""), "subject_id": mid}
        if not mid:
            failed.append({**base, "reason": "url 中没有 subject id"})
            continue

        json_path = RAW_DIR / f"{mid}.json"
        html_path = RAW_DIR / f"{mid}.html"
        if json_path.exists():
            genres, year, reason = parse_json_file(json_path)
            source = "rexxar_api"
        elif html_path.exists():
            genres, year, reason = parse_html_file(html_path)
            source = "desktop_html"
        else:
            entry = checkpoint.get(mid, {})
            detail = entry.get("reason") or "没有缓存（未抓取或抓取失败）"
            failed.append({**base, "reason": f"无缓存：{detail}"})
            continue

        if not genres:
            failed.append({**base, "reason": reason or "类型为空"})
            continue

        items[mid] = {
            "title": movie.get("title", ""),
            "genres": genres,
            "year": year,
            "source": source,
        }
        if year is None:
            year_missing.append({**base, "reason": "缓存中没有可识别的年份"})

    meta = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source_note": (
            "桌面条目页返回反爬挑战页时，使用同一 subject id 的移动端公开数据接口；"
            "genres/year 均直接取自源数据，未做任何推测或补全。"
        ),
        "total": len(movies),
        "with_genres": len(items),
        "failed": len(failed),
        "year_missing": len(year_missing),
    }
    payload = {"meta": meta, "items": items}
    OUTPUT_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    FAILED_PATH.write_text(
        json.dumps({"meta": meta, "year_missing": year_missing, "failed": failed},
                   ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print(f"解析完成：{len(items)}/{len(movies)} 条拿到类型，{len(failed)} 条失败，"
          f"{len(year_missing)} 条缺年份")
    print(f"类型/年份：{OUTPUT_PATH}")
    print(f"失败名单：{FAILED_PATH}")
    if failed:
        print("失败样例：")
        for row in failed[:10]:
            print(f"  - #{row.get('rank')} {row.get('title')}: {row.get('reason')}")
    return 0 if len(items) == len(movies) else 1


if __name__ == "__main__":
    raise SystemExit(main())
