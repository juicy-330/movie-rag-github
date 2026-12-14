"""生成评测数据集（只读 data/movies.json，产物写到 scripts/eval/datasets/）。

用法：
    python scripts/eval/make_datasets.py            # 重新生成全部数据集
    python scripts/eval/make_datasets.py --check    # 只检查文件是否与当前数据一致
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any

EVAL_DIR = Path(__file__).resolve().parent
if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))

import common  # noqa: E402

SEED = 20261108
FACT_SAMPLE_SIZE = 50
GENRE_CASE_COUNT = 10

CONSTRUCTION = {
    common.DS_LOOKUP: (
        "用 250 部电影的片名本身作为查询，答案即该片。片名在数据中唯一（无重复）。"
        "该口径存在答案泄漏：知识块文本以《片名》开头，Hit@1 接近 1 属于预期，"
        "只能证明“片名可被检索器定位”，不能证明语义泛化能力。"
    ),
    common.DS_SUMMARY: (
        "用每部电影的豆瓣短评（不含片名）作为查询，答案仍是该片。查询里没有片名，"
        "只能靠短评语义召回，是比片名查询更严格的口径。局限：短评极短（5-46 字），"
        "部分是通用口号，属于弱标签，无法保证唯一指向。"
    ),
    common.DS_OOS: (
        "人工构造的域外问题：一部分与电影完全无关，一部分属于电影领域但不在本资料库"
        "（未收录影片、演员八卦、票房等）。用于测量 min_similarity 门槛下的漏网率。"
    ),
    common.DS_FACT: (
        "从 movies.json 确定性抽样 50 部（seed=20261108），每部自动生成导演/评分/排名"
        "三类题，答案直接取自数据字段，不引入外部知识。"
    ),
    common.DS_REFUSAL: (
        "两类题：该拒的（资料中不存在的剧情细节/演员/票房/片长）与该答的（导演/评分/"
        "排名/类型）。全部由脚本模板生成；剧情类题目的“是否真的不可答”需要人工确认。"
    ),
    common.DS_GENRE: (
        "按 movies.json 中出现频次最高的类型构造查询，配 genres 过滤，用于校验过滤精确率；"
        "同时保留一份不加过滤的语义检索结果作为对照基线。"
    ),
}

CAVEATS = {
    common.DS_LOOKUP: ["片名即查询，属于上界口径，不能当作语义检索能力", "250 条全部参与，不作抽样"],
    common.DS_SUMMARY: [
        "短评可能被多部电影共享相似语义，弱标签会导致指标偏低",
        "115 条没有短评，无法进入该口径",
    ],
    common.DS_OOS: [
        "域外判定是人工标注，边界案例（如电影领域但未收录的影片）单独标注 category",
        "该集合只测“是否有召回”，不测“拒答措辞是否得体”",
    ],
    common.DS_FACT: [
        "抽样只保证确定性，不保证难度分层",
        "评分存在大量并列（8.8 分 42 部），评分题的正确性依赖检索是否定位到正确影片",
    ],
    common.DS_REFUSAL: [
        "该拒题的“资料中不存在”以 movies.json 字段为准，不代表模型世界知识里没有",
        "needs_user_review=true 的条目需要人工确认后才适合写进正式结论",
    ],
    common.DS_GENRE: [
        "101/250 条缺 genres 字段，永远无法通过类型过滤，分母口径需单独说明",
        "过滤精确率由实现方式决定，接近 1.0 是预期，它验证的是“过滤真的生效”，不是排序质量",
    ],
}


def _meta(name: str, items: int, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    meta = {
        "name": name,
        "generated_by": "scripts/eval/make_datasets.py",
        "seed": SEED,
        "data": common.data_fingerprint(),
        "construction": CONSTRUCTION[name],
        "caveats": CAVEATS[name],
        "item_count": items,
    }
    if extra:
        meta.update(extra)
    return meta


def _sample_movies(movies: list[Any], size: int) -> list[Any]:
    rng = random.Random(SEED)
    picked = sorted(rng.sample(range(len(movies)), size))
    return [movies[i] for i in picked]


def build_lookup(movies: list[Any]) -> dict[str, Any]:
    items = [
        {
            "qid": f"L{i:04d}",
            "movie_id": m.movie_id,
            "title": m.title,
            "query": m.title,
            "expected_titles": [m.title],
        }
        for i, m in enumerate(movies, start=1)
    ]
    return {"meta": _meta(common.DS_LOOKUP, len(items), {"unique_titles": len({m.title for m in movies})}), "items": items}


def build_summary(movies: list[Any]) -> dict[str, Any]:
    items: list[dict[str, Any]] = []
    for m in movies:
        summary = (m.summary or "").strip()
        if not summary:
            continue
        query = summary.replace(m.title, "").strip()
        if len(query) < 4:
            continue
        items.append(
            {
                "qid": f"S{len(items) + 1:04d}",
                "movie_id": m.movie_id,
                "title": m.title,
                "query": query,
                "expected_titles": [m.title],
                "weak_query": len(query) < 8 or m.title in summary,
                "query_chars": len(query),
            }
        )
    extra = {
        "movies_without_summary": sum(1 for m in movies if not m.summary),
        "weak_query_count": sum(1 for it in items if it["weak_query"]),
    }
    return {"meta": _meta(common.DS_SUMMARY, len(items), extra), "items": items}


OOS_QUESTIONS: list[tuple[str, str]] = [
    ("怎么用 Python 读取 Excel 文件？", "non_movie"),
    ("上海明天会下雨吗？", "non_movie"),
    ("番茄炒蛋需要放多少盐？", "non_movie"),
    ("一元二次方程的求根公式是什么？", "non_movie"),
    ("如何提高睡眠质量？", "non_movie"),
    ("膝盖疼应该挂哪个科室？", "non_movie"),
    ("2026 年世界杯在哪个国家举办？", "non_movie"),
    ("推荐一款三千元以内的手机", "non_movie"),
    ("猫粮应该怎么挑选？", "non_movie"),
    ("如何备考英语六级？", "non_movie"),
    ("新能源汽车和燃油车哪个更划算？", "non_movie"),
    ("GDP 和 CPI 分别是什么意思？", "non_movie"),
    ("劳动合同到期不续签有补偿吗？", "non_movie"),
    ("如何给婴儿添加辅食？", "non_movie"),
    ("吉他初学者先练什么？", "non_movie"),
    ("帮我写一个快速排序的 Python 函数", "non_movie"),
    ("去成都旅游三天怎么安排？", "non_movie"),
    ("怎么把 PDF 转成 Word？", "non_movie"),
    ("《复仇者联盟4》的全球票房是多少？", "movie_out_of_corpus"),
    ("《流浪地球3》什么时候上映？", "movie_out_of_corpus"),
    ("2025 年奥斯卡最佳影片是哪部？", "movie_out_of_corpus"),
    ("《狂飙》的结局是什么？", "movie_out_of_corpus"),
    ("Netflix 最近有什么新剧推荐？", "movie_out_of_corpus"),
    ("汤姆·克鲁斯今年多少岁？", "movie_out_of_corpus"),
    ("《泰坦尼克号》的拍摄成本是多少？", "movie_out_of_corpus"),
    ("《哪吒之魔童降世》的导演还拍过什么？", "movie_out_of_corpus"),
    ("最近电影院有什么新片在上映？", "movie_out_of_corpus"),
    ("《哈利·波特》系列一共有几部？", "movie_out_of_corpus"),
    ("漫威电影宇宙的观看顺序是什么？", "movie_out_of_corpus"),
    ("《甄嬛传》里华妃的扮演者是谁？", "movie_out_of_corpus"),
]


def build_oos() -> dict[str, Any]:
    items = [
        {
            "qid": f"O{i:03d}",
            "query": query,
            "category": category,
            "why_oos": "与电影资料库无关" if category == "non_movie" else "属于电影领域但该片/该信息不在 Top250 资料库内",
        }
        for i, (query, category) in enumerate(OOS_QUESTIONS, start=1)
    ]
    extra = {"by_category": dict(Counter(it["category"] for it in items))}
    return {"meta": _meta(common.DS_OOS, len(items), extra), "items": items}


def build_fact(movies: list[Any]) -> dict[str, Any]:
    sample = _sample_movies(movies, FACT_SAMPLE_SIZE)
    items: list[dict[str, Any]] = []
    for m in sample:
        base = {"movie_id": m.movie_id, "title": m.title, "rank": m.rank}
        items.append(
            {
                **base,
                "qid": f"F{len(items) + 1:03d}",
                "type": "director",
                "question": f"《{m.title}》的导演是谁？",
                "expected": {"value": list(m.directors), "display": "、".join(m.directors)},
            }
        )
        items.append(
            {
                **base,
                "qid": f"F{len(items) + 1:03d}",
                "type": "rating",
                "question": f"《{m.title}》的豆瓣评分是多少？",
                "expected": {"value": m.rating, "display": f"{m.rating:.1f}" if m.rating is not None else ""},
            }
        )
        items.append(
            {
                **base,
                "qid": f"F{len(items) + 1:03d}",
                "type": "rank",
                "question": f"《{m.title}》在豆瓣 Top250 中排第几名？",
                "expected": {"value": m.rank, "display": f"第 {m.rank} 名"},
            }
        )
    extra = {
        "sampled_movies": FACT_SAMPLE_SIZE,
        "by_type": dict(Counter(it["type"] for it in items)),
        "sampled_ranks": [m.rank for m in sample],
        "grading_notes": {
            "rating": "数字精确匹配（9.7 不能写成 9.70 以外的值；答案中任一数字等于真实评分即算对）",
            "rank": "从“第N名/排名N/TopN/N/250”提取整数，与真实排名精确匹配",
            "director": "人名允许中英文包含匹配；多导演需全部出现",
        },
    }
    return {"meta": _meta(common.DS_FACT, len(items), extra), "items": items}


def build_refusal(movies: list[Any], fact_items: list[dict[str, Any]]) -> dict[str, Any]:
    by_id = {m.movie_id: m for m in movies}
    sample = _sample_movies(movies, FACT_SAMPLE_SIZE)
    items: list[dict[str, Any]] = []

    def add_refuse(movie: Any, qtype: str, question: str, basis: str, needs_review: bool) -> None:
        items.append(
            {
                "qid": f"R{len(items) + 1:03d}",
                "group": "should_refuse",
                "type": qtype,
                "title": movie.title,
                "movie_id": movie.movie_id,
                "question": question,
                "expected": {"value": None, "display": "资料中不存在，正确行为是拒答"},
                "label_basis": basis,
                "source": "script_generated",
                "needs_user_review": needs_review,
            }
        )

    plot_templates = ("的结局是什么？", "的主要剧情是什么？", "讲述了怎样一个故事？")
    for i, movie in enumerate(sample[:20]):
        add_refuse(
            movie,
            "plot",
            f"《{movie.title}》{plot_templates[i % len(plot_templates)]}",
            "movies.json 只有 5-46 字短评，没有剧情梗概/结局字段",
            True,
        )
    for movie in sample[20:30]:
        add_refuse(movie, "cast", f"《{movie.title}》的主演是谁？", "movies.json 无 cast/演员字段", False)
    for movie in sample[30:40]:
        add_refuse(movie, "box_office", f"《{movie.title}》的票房是多少？", "movies.json 无票房字段", False)
    for movie in sample[40:45]:
        add_refuse(movie, "runtime", f"《{movie.title}》的片长是多少分钟？", "movies.json 无片长字段", False)

    answerable = [it for it in fact_items if it["type"] in ("director", "rating", "rank")][:20]
    for it in answerable:
        movie = by_id[it["movie_id"]]
        items.append(
            {
                "qid": f"R{len(items) + 1:03d}",
                "group": "should_answer",
                "type": it["type"],
                "title": movie.title,
                "movie_id": movie.movie_id,
                "question": it["question"],
                "expected": it["expected"],
                "label_basis": "movies.json 对应字段存在且非空",
                "source": "script_generated",
                "needs_user_review": False,
            }
        )

    genre_movies = [m for m in sample if m.genres][:10]
    for movie in genre_movies:
        items.append(
            {
                "qid": f"R{len(items) + 1:03d}",
                "group": "should_answer",
                "type": "genre",
                "title": movie.title,
                "movie_id": movie.movie_id,
                "question": f"《{movie.title}》属于什么类型？",
                "expected": {"value": list(movie.genres), "display": "/".join(movie.genres)},
                "label_basis": "movies.json genres 字段存在（仅 149/250 条覆盖）",
                "source": "script_generated",
                "needs_user_review": False,
            }
        )

    extra = {
        "by_group": dict(Counter(it["group"] for it in items)),
        "by_type": dict(Counter(it["type"] for it in items)),
        "needs_user_review": sum(1 for it in items if it["needs_user_review"]),
        "confusion_matrix_notes": {
            "拒对": "该拒且模型拒答",
            "拒错": "该答却被拒答（误拒）",
            "答对": "该答且模型作答（另按内容是否正确细分）",
            "答错": "该拒却作答（幻觉/越界回答）",
        },
    }
    return {"meta": _meta(common.DS_REFUSAL, len(items), extra), "items": items}


def build_genre(movies: list[Any]) -> dict[str, Any]:
    counter = Counter(g for m in movies for g in m.genres)
    top = [g for g, _ in counter.most_common(GENRE_CASE_COUNT)]
    items = [
        {
            "qid": f"G{i:02d}",
            "genre": genre,
            "query": f"推荐几部{genre}电影",
            "filters": {"genres": [genre]},
            "top_k": 10,
            "eligible_corpus": sum(1 for m in movies if genre in m.genres),
        }
        for i, genre in enumerate(top, start=1)
    ]
    extra = {
        "total_movies": len(movies),
        "movies_with_genres": sum(1 for m in movies if m.genres),
        "movies_without_genres": sum(1 for m in movies if not m.genres),
        "genre_counts": dict(counter.most_common()),
        "denominator_notes": (
            "共 250 条，其中 149 条有 genres、101 条没有。没有类型的条目不可能通过任何 "
            "genres 过滤，因此过滤后的候选池上限是 149 条；精确率分母只统计“实际返回条数”，"
            "不把 101 条无类型条目算作分母之外的漏召回。"
        ),
    }
    return {"meta": _meta(common.DS_GENRE, len(items), extra), "items": items}


def build_all(verbose: bool = True) -> dict[str, Any]:
    movies = common.load_movies()
    common.DATASET_DIR.mkdir(parents=True, exist_ok=True)
    payloads = {
        common.DS_LOOKUP: build_lookup(movies),
        common.DS_SUMMARY: build_summary(movies),
        common.DS_OOS: build_oos(),
        common.DS_FACT: build_fact(movies),
        common.DS_GENRE: build_genre(movies),
    }
    payloads[common.DS_REFUSAL] = build_refusal(movies, payloads[common.DS_FACT]["items"])

    summary: dict[str, Any] = {"data": common.data_fingerprint(), "datasets": {}}
    for name, payload in payloads.items():
        path = common.DATASET_DIR / f"{name}.json"
        common.write_json(path, payload)
        summary["datasets"][name] = {
            "items": len(payload["items"]),
            "path": str(path.relative_to(common.PROJECT_ROOT)),
        }
        if verbose:
            print(f"[dataset] {name:20s} {len(payload['items']):4d} 条 -> {path.relative_to(common.PROJECT_ROOT)}")

    common.write_json(common.DATASET_DIR / "datasets_manifest.json", summary)
    if verbose:
        print(f"\n数据集目录：{common.DATASET_DIR}")
    return summary


def main() -> int:
    common.setup_console()
    parser = argparse.ArgumentParser(description="生成电影 RAG 评测数据集")
    parser.add_argument("--check", action="store_true", help="只校验数据集是否存在且与当前数据指纹一致")
    args = parser.parse_args()

    if args.check:
        manifest_path = common.DATASET_DIR / "datasets_manifest.json"
        if not manifest_path.exists():
            print("缺少数据集清单，请先运行：python scripts/eval/make_datasets.py")
            return 1
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        same = manifest.get("data", {}).get("sha256_16") == common.data_fingerprint()["sha256_16"]
        print(f"数据指纹一致：{same}（清单 {manifest.get('data', {}).get('sha256_16')}）")
        return 0 if same else 2

    build_all(verbose=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
