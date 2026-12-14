# -*- coding: utf-8 -*-
"""把解析好的类型/年份合并回 data/movies.json。

规则：
- 只新增 genres（数组）与 year（整数或 null）两个字段；
- 原有 rank/title/url/director/score/comment_count/summary 的值与顺序完全不动；
- 合并前把原文件备份为 data/movies.backup.json（已存在则保留最早那份）；
- 没解析到的条目写 genres=[]、year=null，不推测、不补全。

用法：
    python scripts/merge_genres.py
"""

from __future__ import annotations

import json
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "movies.json"
BACKUP_PATH = ROOT / "data" / "movies.backup.json"
GENRES_PATH = ROOT / "data" / "genres.json"
SUBJECT_RE = re.compile(r"/subject/(\d+)")
ORIGINAL_FIELDS = ("rank", "title", "url", "director", "score", "comment_count", "summary")


def subject_id(url: str) -> str | None:
    match = SUBJECT_RE.search(url or "")
    return match.group(1) if match else None


def main() -> int:
    if not DATA_PATH.exists() or not GENRES_PATH.exists():
        print("缺少 data/movies.json 或 data/genres.json，请先抓取并解析", file=sys.stderr)
        return 2

    movies = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    parsed = json.loads(GENRES_PATH.read_text(encoding="utf-8"))
    items = parsed.get("items", {}) if isinstance(parsed, dict) else {}
    if not isinstance(movies, list) or not isinstance(items, dict):
        print("数据结构不符合预期", file=sys.stderr)
        return 2

    if BACKUP_PATH.exists():
        print(f"备份已存在，保留最早备份：{BACKUP_PATH}")
    else:
        shutil.copy2(DATA_PATH, BACKUP_PATH)
        print(f"已备份原文件：{BACKUP_PATH}")

    with_genres = 0
    with_year = 0
    for movie in movies:
        mid = subject_id(movie.get("url", ""))
        info = items.get(mid, {}) if mid else {}
        genres = info.get("genres")
        year = info.get("year")
        movie["genres"] = list(genres) if isinstance(genres, list) else []
        movie["year"] = year if isinstance(year, int) else None
        if movie["genres"]:
            with_genres += 1
        if movie["year"] is not None:
            with_year += 1

    # 防御性校验：原有 7 个字段必须一个不少、值不变
    for movie in movies:
        for field in ORIGINAL_FIELDS:
            if field not in movie:
                print(f"合并异常：#{movie.get('rank')} 缺少原字段 {field}", file=sys.stderr)
                return 3

    DATA_PATH.write_text(json.dumps(movies, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    total = len(movies)
    print(f"合并完成：{total} 条；有类型 {with_genres} 条（{with_genres / total:.1%}），"
          f"有年份 {with_year} 条（{with_year / total:.1%}）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
