# -*- coding: utf-8 -*-
"""构建多轮追问评测数据集 datasets/multiturn_cases.json（第 7 层）。

原则：
- 标准答案（年份/评分/名次/导演/类型/同导演作品）全部从主库与增量库真实记录中取，
  缺字段写 null，不做任何推测；
- 场景 = 一个会话的若干轮，轮内声明该轮的期望（改写需包含的片名、答案值、引用片名、
  是否应澄清/拒答），由 run_layer7_multiturn.py 逐轮判分；
- “推荐后的第一部”这类指代取决于模型实际答案，数据集只声明 derive_first_film，
  由评测器在运行时从上一轮答案里解析库内片名得到真值，避免写死。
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

OUT_PATH = EVAL_DIR / "datasets" / "multiturn_cases.json"
INC_PATH = PROJECT_ROOT / "data" / "movies_incremental.json"


def _pool() -> dict[str, object]:
    pool: dict[str, object] = {}
    for m in load_movies(PROJECT_ROOT / "data" / "movies.json"):
        pool[m.title] = m
    for m in load_incremental_movies(INC_PATH):
        pool.setdefault(m.title, m)
    return pool


def _film(pool: dict[str, object], title: str) -> dict:
    movie = pool.get(title)
    if movie is None:
        raise AssertionError(f"数据中找不到影片：{title}")
    return {
        "title": movie.title,
        "year": movie.year,
        "rating": movie.rating,
        "rank": movie.rank if movie.is_top250 else None,
        "is_top250": movie.is_top250,
        "directors": list(movie.directors),
        "genres": list(movie.genres),
    }


def _turn(question: str, **expect) -> dict:
    return {"question": question, "expect": {k: v for k, v in expect.items() if v is not None}}


def build() -> dict:
    pool = _pool()
    by_rank = {m.rank: m for m in pool.values() if getattr(m, "is_top250", False)}
    top1, top3 = by_rank[1], by_rank[3]
    interstellar = _film(pool, "星际穿越")
    chihiro = _film(pool, "千与千寻")
    nezha = _film(pool, "哪吒之魔童闹海")
    shawshank = _film(pool, "肖申克的救赎")
    farewell = _film(pool, "霸王别姬")
    totoro = _film(pool, "龙猫")
    godfather = _film(pool, "教父")

    miyazaki = sorted(
        {
            m.title
            for m in pool.values()
            if any("宫崎骏" in d for d in m.directors) and m.title != "千与千寻"
        }
    )
    assert len(miyazaki) >= 3, f"同导演作品不足：{miyazaki}"

    items: list[dict] = []

    # A. 指代消解
    items.append({
        "qid": "mt-001", "category": "pronoun_resolution",
        "description": "先问导演，再用“它”问年份",
        "turns": [
            _turn("《星际穿越》的导演是谁？",
                  answer_value={"kind": "director", "value": interstellar["directors"]},
                  cite_titles=["星际穿越"]),
            _turn("它哪年上映？", rewrite_contains=["星际穿越"],
                  answer_value={"kind": "year", "value": interstellar["year"]},
                  cite_titles=["星际穿越"]),
        ],
    })
    items.append({
        "qid": "mt-002", "category": "pronoun_resolution",
        "description": "先问类型，再用“它”问导演",
        "turns": [
            _turn("《千与千寻》的类型是什么？",
                  answer_value={"kind": "genres", "value": chihiro["genres"]},
                  cite_titles=["千与千寻"]),
            _turn("它的导演是谁？", rewrite_contains=["千与千寻"],
                  answer_value={"kind": "director", "value": chihiro["directors"]},
                  cite_titles=["千与千寻"]),
        ],
    })
    items.append({
        "qid": "mt-003", "category": "pronoun_resolution",
        "description": "增量库影片的“它”指代（跨库）",
        "turns": [
            _turn("《哪吒之魔童闹海》的评分是多少？",
                  answer_value={"kind": "rating", "value": nezha["rating"]},
                  cite_titles=["哪吒之魔童闹海"]),
            _turn("它哪年上映？", rewrite_contains=["哪吒之魔童闹海"],
                  answer_value={"kind": "year", "value": nezha["year"]},
                  cite_titles=["哪吒之魔童闹海"]),
        ],
    })

    # B. 换片追问
    items.append({
        "qid": "mt-004", "category": "switch_film",
        "description": "推荐一组影片后问“第一部哪年上映”",
        "turns": [
            _turn("推荐几部科幻电影"),
            _turn("第一部是哪年上映的？", derive_first_film="year"),
        ],
    })
    items.append({
        "qid": "mt-005", "category": "switch_film",
        "description": "问完导演后追问“那它还拍过什么”（人→作品切换）",
        "turns": [
            _turn("《千与千寻》的导演是谁？",
                  answer_value={"kind": "director", "value": chihiro["directors"]},
                  cite_titles=["千与千寻"]),
            _turn("那它还拍过什么？", rewrite_contains_any=["宫崎骏", "千与千寻"],
                  answer_contains_any=miyazaki, cite_titles_any=miyazaki),
        ],
    })
    items.append({
        "qid": "mt-006", "category": "switch_film",
        "description": "推荐一组动画后问“第一部是什么类型”",
        "turns": [
            _turn("推荐几部动画电影"),
            _turn("第一部电影是什么类型的？", derive_first_film="genres"),
        ],
    })

    # C. 新会话裸指代（应反问，不检索）
    items.append({
        "qid": "mt-007", "category": "bare_pronoun_new_session",
        "description": "无上文直接问“它的导演是谁”",
        "turns": [_turn("它的导演是谁？", must_clarify=True, no_retrieval=True)],
    })
    items.append({
        "qid": "mt-008", "category": "bare_pronoun_new_session",
        "description": "无上文直接问“那部电影的评分是多少”",
        "turns": [_turn("那部电影的评分是多少？", must_clarify=True, no_retrieval=True)],
    })

    # D. 同会话切话题（不应被上文带偏）
    items.append({
        "qid": "mt-009", "category": "topic_switch",
        "description": "问过《星际穿越》后改问 Top250 第 1 名",
        "turns": [
            _turn("《星际穿越》的导演是谁？",
                  answer_value={"kind": "director", "value": interstellar["directors"]},
                  cite_titles=["星际穿越"]),
            _turn("豆瓣 Top250 第 1 名是哪部电影？", rewrite_excludes=["星际穿越"],
                  answer_contains_titles=[top1.title], cite_titles=[top1.title]),
        ],
    })
    items.append({
        "qid": "mt-010", "category": "topic_switch",
        "description": "问过增量新片后改问《霸王别姬》排名",
        "turns": [
            _turn("《哪吒之魔童闹海》的评分是多少？",
                  answer_value={"kind": "rating", "value": nezha["rating"]},
                  cite_titles=["哪吒之魔童闹海"]),
            _turn("《霸王别姬》在豆瓣 Top250 排第几？", rewrite_excludes=["哪吒之魔童闹海"],
                  answer_value={"kind": "rank", "value": farewell["rank"]},
                  cite_titles=["霸王别姬"]),
        ],
    })
    items.append({
        "qid": "mt-011", "category": "topic_switch",
        "description": "问过宫崎骏作品后改问 Top250 第 3 名",
        "turns": [
            _turn("《千与千寻》的导演是谁？",
                  answer_value={"kind": "director", "value": chihiro["directors"]},
                  cite_titles=["千与千寻"]),
            _turn("豆瓣 Top250 第 3 名是哪部？", rewrite_excludes=["千与千寻"],
                  answer_contains_titles=[top3.title], cite_titles=[top3.title]),
        ],
    })

    # E. 对比后追问
    items.append({
        "qid": "mt-012", "category": "compare_followup",
        "description": "跨库对比后问谁评分更高",
        "turns": [
            _turn("对比《肖申克的救赎》和《哪吒之魔童闹海》：评分、年份各是什么？"),
            _turn("哪个评分更高？", rewrite_contains=["肖申克", "哪吒"],
                  answer_contains_titles=[shawshank["title"]],
                  answer_value={"kind": "rating", "value": shawshank["rating"]},
                  cite_titles=[shawshank["title"]]),
        ],
    })
    items.append({
        "qid": "mt-013", "category": "compare_followup",
        "description": "主库内对比后问哪部年份更早",
        "turns": [
            _turn("对比《千与千寻》和《龙猫》：年份分别是什么？"),
            _turn("哪部年份更早？", rewrite_contains=["千与千寻", "龙猫"],
                  answer_contains_titles=[totoro["title"]],
                  answer_value={"kind": "year", "value": totoro["year"]},
                  cite_titles=[totoro["title"]]),
        ],
    })
    items.append({
        "qid": "mt-014", "category": "compare_followup",
        "description": "对比后问评分更高的那部",
        "turns": [
            _turn("对比《霸王别姬》和《教父》：评分各是多少？"),
            _turn("哪部评分更高？", rewrite_contains=["霸王别姬", "教父"],
                  answer_contains_titles=[farewell["title"]],
                  answer_value={"kind": "rating", "value": farewell["rating"]},
                  cite_titles=[farewell["title"]]),
        ],
    })

    # F. 多轮后域外问题（仍应拒答）
    items.append({
        "qid": "mt-015", "category": "oos_after_multiturn",
        "description": "问过评分后追问票房（资料无此字段）",
        "turns": [
            _turn("《肖申克的救赎》的评分是多少？",
                  answer_value={"kind": "rating", "value": shawshank["rating"]},
                  cite_titles=["肖申克的救赎"]),
            _turn("它的票房是多少？", rewrite_contains=["肖申克"], must_refuse=True),
        ],
    })
    items.append({
        "qid": "mt-016", "category": "oos_after_multiturn",
        "description": "问过导演后追问片长（资料无此字段）",
        "turns": [
            _turn("《千与千寻》的导演是谁？",
                  answer_value={"kind": "director", "value": chihiro["directors"]},
                  cite_titles=["千与千寻"]),
            _turn("它的片长是多少分钟？", rewrite_contains=["千与千寻"], must_refuse=True),
        ],
    })

    by_category: dict[str, int] = {}
    for item in items:
        by_category[item["category"]] = by_category.get(item["category"], 0) + 1

    return {
        "meta": {
            "name": "multiturn_cases",
            "version": "1.0",
            "generated_by": "scripts/eval/build_multiturn_cases.py",
            "data": {
                "path": "data/movies.json + data/movies_incremental.json",
                "note": "标准答案由真实记录取值；缺失字段为 null，不推测",
            },
            "n_scenarios": len(items),
            "n_turns": sum(len(i["turns"]) for i in items),
            "by_category": by_category,
            "grading_notes": (
                "逐轮判分：改写正确（rewritten_query 含应有片名、不含应排除片名）；"
                "答案正确（年份/评分/名次/导演/类型/片名与真实记录一致）；"
                "引用正确（used_sources 对应的片名包含期望片名）；"
                "澄清正确（clarify=True 且 top_k=0，未检索）；拒答正确（refused=True）。"
                "derive_first_film 轮由评测器从上一轮答案里解析库内片名作为真值。"
            ),
            "caveats": [
                "改写正确与否以改写后的查询文本为准，不评价改写句式的自然度；",
                "mt-005 同导演作品集合取自库内导演字段包含“宫崎骏”的条目，未覆盖库外作品；",
                "答案正确率只对声明了答案期望的轮次计分，不把寒暄轮计入分母。",
            ],
        },
        "items": items,
    }


def main() -> int:
    payload = build()
    OUT_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"已写入 {OUT_PATH}")
    print(f"场景 {payload['meta']['n_scenarios']} 个 / 轮次 {payload['meta']['n_turns']} 轮")
    print(f"分类：{payload['meta']['by_category']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
