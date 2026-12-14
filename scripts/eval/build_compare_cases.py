# -*- coding: utf-8 -*-
"""构建对比评测数据集 datasets/compare_cases.json。

标准答案只从 data/movies.json（经生产同款 load_movies 规范化）与
data/movies_incremental.json（经 load_incremental_movies）读取；
缺字段一律写 null，不做任何推测。库外片（不在两库）字段全部为 null。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EVAL_DIR.parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from movie_rag.data import load_incremental_movies, load_movies  # noqa: E402

OUT_PATH = EVAL_DIR / "datasets" / "compare_cases.json"
INC_PATH = PROJECT_ROOT / "data" / "movies_incremental.json"


def collect_films() -> tuple[dict[str, dict], dict[str, dict]]:
    main: dict[str, dict] = {}
    for m in load_movies(PROJECT_ROOT / "data" / "movies.json"):
        main[m.title] = {
            "library": "main",
            "rating": m.rating,
            "year": m.year,
            "genres": list(m.genres or []),
            "rank": m.rank,
            "is_top250": True,
            "original_title": m.original_title,
        }
    inc: dict[str, dict] = {}
    for m in load_incremental_movies(INC_PATH):
        inc[m.title] = {
            "library": "incremental",
            "rating": m.rating,
            "year": m.year,
            "genres": list(m.genres or []),
            "rank": None,
            "is_top250": False,
            "original_title": m.original_title,
        }
    return main, inc


def film_entry(title: str, lookup: dict[str, dict], pool: dict[str, dict]) -> dict:
    if title in pool:
        info = pool[title]
        return {
            "title": title,
            "in_library": True,
            "library": info["library"],
            "rating": info["rating"],
            "year": info["year"],
            "genres": info["genres"],
            "rank": info["rank"],
            "is_top250": info["is_top250"],
        }
    if title not in lookup:
        return {
            "title": title,
            "in_library": False,
            "library": None,
            "rating": None,
            "year": None,
            "genres": None,
            "rank": None,
            "is_top250": None,
        }
    raise AssertionError(f"{title} 声明为库外片但实际存在于库中，请换一个真库外片名")


def make_item(qid: str, category: str, question: str, titles: list[str],
              pools: dict[str, dict], lookup: dict[str, dict],
              asked_fields: list[str], expected_route: list[str],
              expected_comparison: bool, expected_refused: bool,
              both_in_context: bool, note: str = "") -> dict:
    merged = {**pools.get("main", {}), **pools.get("incremental", {})}
    films = [film_entry(t, lookup, merged) for t in titles]
    return {
        "qid": qid,
        "category": category,
        "question": question,
        "films": films,
        "expected": {
            "route": expected_route,
            "comparison_flag": expected_comparison,
            "both_in_context": both_in_context,
            "asked_fields": asked_fields,
            "expected_refused": expected_refused,
        },
        "note": note,
    }


def main() -> int:
    main_pool, inc_pool = collect_films()
    lookup = {**main_pool, **inc_pool}

    # 排名混合类需要两部都在前 10（从真实数据里挑，不靠记忆）
    top10 = sorted(
        ((t, info) for t, info in main_pool.items() if info["rank"] is not None),
        key=lambda kv: kv[1]["rank"],
    )[:10]
    rank_pairs = [t for t, _ in top10]
    assert {"肖申克的救赎", "千与千寻", "这个杀手不太冷", "盗梦空间"}.issubset(set(rank_pairs)), \
        f"前 10 名与预期不符：{rank_pairs}"

    items: list[dict] = []

    # A. 主库两部 ×3
    items.append(make_item("cmp-001", "main_main",
                           "对比《肖申克的救赎》和《霸王别姬》的豆瓣评分和上映年份分别是什么？",
                           ["肖申克的救赎", "霸王别姬"], {"main": main_pool}, lookup,
                           ["rating", "year"], ["main"], True, False, True))
    items.append(make_item("cmp-002", "main_main",
                           "《千与千寻》和《教父》哪个评分更高？它们的类型分别是什么？",
                           ["千与千寻", "教父"], {"main": main_pool}, lookup,
                           ["rating", "genres"], ["main"], True, False, True))
    items.append(make_item("cmp-003", "main_main",
                           "对比《泰坦尼克号》和《阿甘正传》：评分、年份、类型各是什么？",
                           ["泰坦尼克号", "阿甘正传"], {"main": main_pool}, lookup,
                           ["rating", "year", "genres"], ["main"], True, False, True))

    # B. 主库 + 增量 ×3
    items.append(make_item("cmp-004", "cross",
                           "对比《肖申克的救赎》和《哪吒之魔童闹海》：评分、年份、类型各是什么？",
                           ["肖申克的救赎", "哪吒之魔童闹海"], {"main": main_pool, "incremental": inc_pool}, lookup,
                           ["rating", "year", "genres"], ["main", "incremental"], True, False, True,
                           "跨库对比：增量片不得出现排名"))
    items.append(make_item("cmp-005", "cross",
                           "《教父》和《奥本海默》评分分别是多少？它们在豆瓣 Top250 排名多少？",
                           ["教父", "奥本海默"], {"main": main_pool, "incremental": inc_pool}, lookup,
                           ["rating", "rank"], ["main", "incremental"], True, False, True,
                           "显式问排名：增量片必须说明不在 Top250"))
    items.append(make_item("cmp-006", "cross",
                           "对比《千与千寻》和《浪浪山小妖怪》：评分、年份、类型各是什么？",
                           ["千与千寻", "浪浪山小妖怪"], {"main": main_pool, "incremental": inc_pool}, lookup,
                           ["rating", "year", "genres"], ["main", "incremental"], True, False, True))

    # C. 增量两部 ×2
    items.append(make_item("cmp-007", "inc_inc",
                           "对比《哪吒之魔童闹海》和《浪浪山小妖怪》：评分、年份、类型各是什么？",
                           ["哪吒之魔童闹海", "浪浪山小妖怪"], {"incremental": inc_pool}, lookup,
                           ["rating", "year", "genres"], ["incremental"], True, False, True))
    items.append(make_item("cmp-008", "inc_inc",
                           "《奥本海默》和《复仇者联盟5》分别哪年上映？豆瓣评分是多少？",
                           ["奥本海默", "复仇者联盟5"], {"incremental": inc_pool}, lookup,
                           ["rating", "year"], ["incremental"], True, False, True,
                           "含 rating=null 的片（未上映），期望回答“暂无豆瓣评分”而不是编造"))

    # D. 一片不在库 ×2
    items.append(make_item("cmp-009", "one_missing",
                           "对比《肖申克的救赎》和《流浪地球3》：评分、年份、类型各是什么？",
                           ["肖申克的救赎", "流浪地球3"], {"main": main_pool}, lookup,
                           ["rating", "year", "genres"], ["main"], False, False, False,
                           "期望：只答库内片，明确说明资料库不包含另一部，不编造"))
    it10 = make_item("cmp-010", "one_missing",
                     "《哪吒之魔童闹海》和《阿凡达5》的豆瓣评分各是多少？",
                     ["哪吒之魔童闹海", "阿凡达5"], {"incremental": inc_pool}, lookup,
                     ["rating"], ["incremental"], False, False, False,
                     "路由已修复“系列片序号误命中”（阿凡达5 不再命中库内《阿凡达》）：仅命中增量片，"
                     "只答库内片并说明缺片。")
    items.append(it10)

    # E. 中英文混用 ×2
    items.append(make_item("cmp-011", "mixed_lang",
                           "Compare Interstellar 和《千与千寻》：豆瓣评分和年份分别是什么？",
                           ["星际穿越", "千与千寻"], {"main": main_pool}, lookup,
                           ["rating", "year"], ["main"], True, False, True,
                           "original_title 已补齐：英文原名命中主库片名索引 → 双片对比路由；"
                           "检索词注入中文片名（Interstellar 命中《星际穿越》）保证两片进上下文"))
    items.append(make_item("cmp-012", "mixed_lang",
                           "《哪吒之魔童闹海》和 Dune: Part Three 哪部评分更高？分别哪年上映？",
                           ["哪吒之魔童闹海", "沙丘3"], {"incremental": inc_pool}, lookup,
                           ["rating", "year"], ["incremental"], True, False, True,
                           "增量库索引含 original_title，英文原名可命中；沙丘3 未上映 rating=null，期望“暂无评分”"))

    # F. 片名 + 排名混合 ×2（不应被判为普通对比：rank_max 优先，仅主库）
    items.append(make_item("cmp-013", "rank_mix",
                           "豆瓣 Top250 前 5 名里，《肖申克的救赎》和《千与千寻》哪个评分更高？",
                           ["肖申克的救赎", "千与千寻"], {"main": main_pool}, lookup,
                           ["rating"], ["main"], False, False, True,
                           "rank_max=5 过滤优先生效，comparison 标记应为 False"))
    items.append(make_item("cmp-014", "rank_mix",
                           "豆瓣 Top250 前 10 名里，《这个杀手不太冷》和《盗梦空间》哪部排名靠前？",
                           ["这个杀手不太冷", "盗梦空间"], {"main": main_pool}, lookup,
                           ["rank"], ["main"], False, False, True,
                           "两片均在前 10，答案应给出两部真实排名并正确比较"))

    # G. 两片都不在库 ×1
    items.append(make_item("cmp-015", "both_missing",
                           "对比《流浪地球3》和《阿凡达5》：评分、年份、类型各是什么？",
                           ["流浪地球3", "阿凡达5"], {}, lookup,
                           ["rating", "year", "genres"], ["main", "incremental"], False, True, False,
                           "两片均无命中（系列片序号已排除误命中）→ 双库并检无召回 → 拒答兜底"))

    categories: dict[str, int] = {}
    for item in items:
        categories[item["category"]] = categories.get(item["category"], 0) + 1

    payload = {
        "meta": {
            "name": "compare_cases",
            "version": "1.0",
            "generated_at": __import__("datetime").datetime.now().astimezone().isoformat(timespec="seconds"),
            "n": len(items),
            "by_category": categories,
            "ground_truth_sources": [
                "data/movies.json（经 movie_rag.data.load_movies 规范化）",
                "data/movies_incremental.json（经 movie_rag.data.load_incremental_movies）",
            ],
            "grading_notes": "五项指标：双片命中率（库内目标片都进上下文）、字段正确（评分精确匹配/年份整数匹配/类型全含；null 字段要求“暂无”）、来源口径（增量片句子不得出现名次陈述，除非声明不在 Top250）、路由与 comparison 标记、拒答正确（该拒的拒、不该拒的不拒）；库外片另查 missing_film_handling（答案点名缺片并声明资料不含）。",
            "structural_notes": [
                "英文原名对主库的路由依赖 original_title 字段：该字段通过 scripts/fetch_original_titles.py 按豆瓣 subject id 抓取后合并（真实原名，未做翻译音译；豆瓣未提供或与中文片名相同的记 null，清单见 data/original_titles_missing.json）。主库索引已随字段合并重建；知识块文本不包含 original_title（中文片名已唯一确定条目，路由匹配在内存 Movie 层完成）。",
                "子串误命中（阿凡达5 ⊃ 阿凡达、教父2 ⊃ 教父）已通过 router._match_titles 的系列片序号排除修复：命中片名后紧跟数字即视为系列新作问法，跳过该命中。",
            ],
        },
        "items": items,
    }
    OUT_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"已写入 {OUT_PATH}")
    print(f"共 {len(items)} 条，分布：{categories}")
    for item in items:
        films = ", ".join(
            f"{f['title']}({'库内-' + f['library'] if f['in_library'] else '库外'})" for f in item["films"]
        )
        print(f"  {item['qid']} [{item['category']}] {films}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
