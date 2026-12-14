# -*- coding: utf-8 -*-
"""一键补齐类型/年份：补爬 → 合并 → 重建索引 → 快速验证。

给初学者用的一条命令：
    python scripts/refresh_genres.py

它内部依次执行（每一步都会打印原始输出）：
    1) scripts/fetch_genres.py     断点续爬，跳过已成功条目
    2) scripts/parse_cached_genres.py  离线解析缓存 → data/genres.json
    3) scripts/merge_genres.py     自动备份后合并 genres/year 回 movies.json
    4) data/missing_genres.json    导出仍缺类型的条目（按 rank 排序）
    5) scripts/build_index.py --force  重建索引
    6) 三条固定查询做快速验证

重要：第 1 步因豆瓣限流提前熔断、或第 2 步有部分条目解析失败时，
**不会整体中止**，会用「已抓到的部分」继续完成合并与重建，并提示
"本次未抓到的条目仍为空，可稍后再跑"。

常用参数：
    --skip-fetch                 不抓取，只用现有缓存走完合并+重建
    --missing-only               只重新生成 data/missing_genres.json 并打印前 20 条
    --ids 1291562,1297574        只补指定 subject id（答辩演示用）
    --delay-min 5 --delay-max 8  放慢频率（默认 4–6 秒）
    --cooldown 90                被限流后的冷却基数（秒）
    --max-consecutive-limit 3    连续多少条限流就停止本次抓取
"""

from __future__ import annotations

import argparse
import json
import re
import shlex
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "movies.json"
MISSING_PATH = ROOT / "data" / "missing_genres.json"
SUBJECT_RE = re.compile(r"/subject/(\d+)")
VERIFY_QUERIES = (
    "推荐几部动画电影",
    "推荐几部科幻电影",
    "《肖申克的救赎》评分是多少",
)


def subject_id(url: str) -> str | None:
    match = SUBJECT_RE.search(url or "")
    return match.group(1) if match else None


def run_step(name: str, args: list[str], tolerate_failure: bool = False) -> int:
    """运行一个子步骤。tolerate_failure=True 时非零退出码只告警、不中止。"""
    print(f"\n{'=' * 70}\n[{name}] {' '.join(args)}\n{'=' * 70}", flush=True)
    code = subprocess.run([sys.executable, *args], cwd=str(ROOT)).returncode
    if code != 0:
        if tolerate_failure:
            print(f"[{name}] 退出码 {code}（部分失败，按已抓到的部分继续）", flush=True)
        else:
            print(f"[{name}] 退出码 {code}，流程中止", flush=True)
    return code


def write_missing_report(print_top: int = 20) -> list[dict]:
    """导出 genres 为空的条目，按 rank 排序；同时打印前 N 条。"""
    movies = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    missing: list[dict] = []
    for movie in movies:
        if not movie.get("genres"):
            mid = subject_id(movie.get("url", ""))
            missing.append(
                {
                    "rank": movie.get("rank"),
                    "title": movie.get("title", ""),
                    "subject_id": mid,
                    "url": movie.get("url", ""),
                    "score": movie.get("score", ""),
                }
            )
    missing.sort(key=lambda row: (row.get("rank") is None, row.get("rank") or 0))

    total = len(movies)
    have = total - len(missing)
    payload = {
        "meta": {
            "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "total": total,
            "with_genres": have,
            "missing_genres": len(missing),
            "coverage": round(have / total, 4) if total else 0,
            "note": (
                "这里只列出 genres 为空的条目，字段均来自 movies.json 原值；"
                "未抓到的类型保持为空，没有推测。用 --ids 定向补齐时可直接复制 subject_id。"
            ),
        },
        "missing": missing,
    }
    MISSING_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"\n仍缺类型的条目：{len(missing)}/{total}（覆盖率 {have / total:.1%}）")
    print(f"名单已写入：{MISSING_PATH}")
    if missing:
        print(f"按 rank 排序前 {min(print_top, len(missing))} 条：")
        for row in missing[:print_top]:
            print(
                f"  #{row['rank']:<4} {row['title']}  score={row['score']}  "
                f"id={row['subject_id']}  {row['url']}"
            )
    return missing


def verify_queries(top_k: int = 3) -> None:
    """重建索引后用固定查询做召回自检（不需要 API Key）。"""
    sys.path.insert(0, str(ROOT))
    from movie_rag import get_engine  # 延迟导入，确保在重建之后加载新索引

    print(f"\n{'=' * 70}\n[验证] 重建后的固定查询 top{top_k}\n{'=' * 70}", flush=True)
    engine = get_engine()
    for question in VERIFY_QUERIES:
        result = engine.retrieve(question, top_k=top_k)
        print(f"\n问题：{question}（扫描 {result.scanned} 条，命中 {len(result.hits)} 条）")
        for i, hit in enumerate(result.hits, start=1):
            movie = hit.movie
            extra = []
            if movie.year is not None:
                extra.append(f"{movie.year}年")
            if movie.genres:
                extra.append("/".join(movie.genres))
            suffix = f"  ({'，'.join(extra)})" if extra else "  (无年份/类型)"
            print(f"  [{i}] {movie.title}  sim={hit.score:.4f}{suffix}")


def main() -> int:
    parser = argparse.ArgumentParser(description="一键补爬类型/年份、合并、重建索引并验证")
    parser.add_argument("--skip-fetch", action="store_true", help="不抓取，直接解析现有缓存并合并重建")
    parser.add_argument("--missing-only", action="store_true", help="只重新生成 missing_genres.json")
    parser.add_argument("--ids", default="", help="只补指定 subject id（逗号分隔）")
    parser.add_argument("--delay-min", type=float, default=4.0)
    parser.add_argument("--delay-max", type=float, default=6.0)
    parser.add_argument("--cooldown", type=float, default=90.0)
    parser.add_argument("--max-consecutive-limit", type=int, default=3)
    parser.add_argument("--fetch-args", default="", help="透传给 fetch_genres.py 的额外参数")
    parser.add_argument("--top-k", type=int, default=3, help="验证查询的 top-k")
    args = parser.parse_args()

    if not DATA_PATH.exists():
        print(f"找不到数据文件：{DATA_PATH}", file=sys.stderr)
        return 2

    if args.missing_only:
        write_missing_report()
        return 0

    fetch_code = 0
    if not args.skip_fetch:
        fetch_cmd = [
            "scripts/fetch_genres.py",
            "--delay-min", str(args.delay_min),
            "--delay-max", str(args.delay_max),
            "--cooldown", str(args.cooldown),
            "--max-consecutive-limit", str(args.max_consecutive_limit),
        ]
        if args.ids:
            fetch_cmd += ["--ids", args.ids]
        if args.fetch_args:
            fetch_cmd += shlex.split(args.fetch_args)
        # 限流熔断属于预期情况，不能因此中止后续合并与重建
        fetch_code = run_step("1/5 补爬", fetch_cmd, tolerate_failure=True)

    parse_code = run_step("2/5 解析缓存", ["scripts/parse_cached_genres.py"], tolerate_failure=True)
    if parse_code != 0:
        print("[提示] 有部分条目仍未拿到类型，继续用已解析的部分合并。", flush=True)

    if run_step("3/5 合并回 movies.json", ["scripts/merge_genres.py"]) != 0:
        return 3

    write_missing_report()

    if run_step("4/5 重建索引", ["scripts/build_index.py", "--force"]) != 0:
        return 4

    verify_queries(top_k=args.top_k)

    print(f"\n{'=' * 70}\n完成。")
    if fetch_code != 0:
        print(
            "本次抓取未完整完成（常见原因是豆瓣 IP 限流，也可能是网络中断）："
            "未抓到的条目仍为空，可稍后再跑本脚本（已成功的会跳过）。"
        )
    print("可稍后再跑：python scripts/refresh_genres.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
