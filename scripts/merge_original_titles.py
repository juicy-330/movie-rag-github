# -*- coding: utf-8 -*-
"""把抓取到的 original_title 合并进 data/movies.json。

规则：
- 合并前先备份到 data/movies.backup_before_original_title.json（已存在则不覆盖）；
- 原有字段一个不改、键顺序不重排：只在每条末尾追加 original_title 键
  （JSON 键追加不影响语义，但物理上无法"原地插入"，故逐条重建 dict 时严格保持原键顺序）；
- 库内原本已有的 original_title 一律不覆盖；
- 抓取失败/无原名的条目写 null，与 missing 清单一致。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "movies.json"
BACKUP_PATH = ROOT / "data" / "movies.backup_before_original_title.json"
FETCH_PATH = ROOT / "data" / "original_titles.json"

SUBJECT_RE = __import__("re").compile(r"/subject/(\d+)")


def main() -> int:
    if not FETCH_PATH.exists():
        print("[error] 请先运行 fetch_original_titles.py")
        return 1

    payload = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    rows = payload.get("data") if isinstance(payload, dict) else payload
    fetch = json.loads(FETCH_PATH.read_text(encoding="utf-8"))["data"]

    if not BACKUP_PATH.exists():
        BACKUP_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[backup] 原始数据已备份 → {BACKUP_PATH.name}")
    else:
        print(f"[backup] 备份已存在，不覆盖：{BACKUP_PATH.name}")

    changed, kept_old, null_count = 0, 0, 0
    for row in rows:
        match = SUBJECT_RE.search(str(row.get("url") or ""))
        fetched = fetch.get(match.group(1)) if match else None
        if "original_title" in row and row["original_title"]:
            kept_old += 1  # 已有合法值，绝不覆盖
            continue
        # 追加到 dict 末尾：Python 3.7+ dict 保序，重建时不改动既有键的相对顺序
        merged = {k: v for k, v in row.items() if k != "original_title"}
        merged["original_title"] = fetched if fetched else None
        if merged["original_title"]:
            changed += 1
        else:
            null_count += 1
        row.clear()
        row.update(merged)

    DATA_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[done] 新补 {changed} 条，保留原有 {kept_old} 条，null {null_count} 条 → {DATA_PATH.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
