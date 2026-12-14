"""第 2 层：min_similarity 阈值扫描 + genres 过滤精确率（零成本）。

阈值扫描：0.20 → 0.60，步长 0.05。每一档同时记录
- 真问题命中率（top_k=5 内是否召回目标影片）
- 域外问题漏网率（是否至少返回 1 条）
真问题用两套口径（事实题 / 短评查询），避免只看片名查询得到虚高的曲线。

类型过滤：同一批类型查询分别在有过滤 / 无过滤下检索，用 movies.json 的 genres
独立校验返回结果，输出精确率与对照基线。
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

EVAL_DIR = Path(__file__).resolve().parent
if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))

import common  # noqa: E402

THRESHOLDS = [round(0.20 + 0.05 * i, 2) for i in range(9)]


def _query_of(item: dict[str, Any]) -> str:
    """事实题用 question 字段，检索数据集用 query 字段，这里统一取。"""
    return item.get("query") or item.get("question") or ""


def _expected_of(item: dict[str, Any]) -> list[str]:
    return list(item.get("expected_titles") or [item["title"]])


def _scan_thresholds(retriever: Any, sets: dict[str, list[dict[str, Any]]], oos: list[dict[str, Any]], top_k: int) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    leak_examples: dict[str, Any] = {}
    for threshold in THRESHOLDS:
        series: dict[str, Any] = {}
        for name, items in sets.items():
            hits = 0
            total_hits = 0
            for item in items:
                result = retriever.search(_query_of(item), top_k=top_k, min_similarity=threshold)
                titles = [h.movie.title for h in result.hits]
                if any(t in _expected_of(item) for t in titles):
                    hits += 1
                total_hits += len(titles)
            series[name] = {
                "n": len(items),
                "hit_rate": common.ratio(hits, len(items)) if items else None,
                "avg_returned": round(total_hits / len(items), 2) if items else None,
            }

        leaked = 0
        oos_returned = 0
        examples: list[dict[str, Any]] = []
        for item in oos:
            result = retriever.search(item["query"], top_k=top_k, min_similarity=threshold)
            if result.hits:
                leaked += 1
                oos_returned += len(result.hits)
                if len(examples) < 5:
                    examples.append(
                        {
                            "query": item["query"],
                            "category": item["category"],
                            "top1_title": result.hits[0].movie.title,
                            "top1_similarity": round(float(result.hits[0].score), 4),
                        }
                    )

        row = {
            "threshold": threshold,
            "true_fact_n": series["fact"]["n"],
            "true_fact_hit_rate": series["fact"]["hit_rate"],
            "true_fact_avg_returned": series["fact"]["avg_returned"],
            "true_summary_n": series["summary"]["n"],
            "true_summary_hit_rate": series["summary"]["hit_rate"],
            "true_summary_avg_returned": series["summary"]["avg_returned"],
            "oos_n": len(oos),
            "oos_leak_rate": common.ratio(leaked, len(oos)),
            "oos_avg_returned": round(oos_returned / len(oos), 2) if oos else None,
        }
        rows.append(row)
        leak_examples[f"{threshold:.2f}"] = examples
        print(
            f"[2] threshold={threshold:.2f}  fact_hit={_pct(row['true_fact_hit_rate'])}  "
            f"summary_hit={_pct(row['true_summary_hit_rate'])}  oos_leak={_pct(row['oos_leak_rate'])}"
        )

    zero_leak = [r for r in rows if r["oos_leak_rate"] == 0]
    if zero_leak:
        best = max(zero_leak, key=lambda r: (r["true_fact_hit_rate"] or 0, r["true_summary_hit_rate"] or 0))
        recommendation = {
            "criterion": "在域外漏网率为 0 的档位中，取事实题命中率最高者（并列时看短评口径）",
            "threshold": best["threshold"],
            "true_fact_hit_rate": best["true_fact_hit_rate"],
            "true_summary_hit_rate": best["true_summary_hit_rate"],
        }
    else:
        lowest = min(rows, key=lambda r: (r["oos_leak_rate"] or 0, -(r["true_summary_hit_rate"] or 0)))
        recommendation = {
            "criterion": "在 0.20-0.60 范围内不存在域外漏网率为 0 的档位；给出漏网率最低且短评命中最高的一档",
            "threshold": None,
            "lowest_leak_threshold": lowest["threshold"],
            "lowest_leak_rate": lowest["oos_leak_rate"],
            "true_summary_hit_rate_at_lowest_leak": lowest["true_summary_hit_rate"],
        }
    return rows, recommendation, leak_examples


def _genre_scan(retriever: Any, cases: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    micro_returned = micro_exact = micro_loose = 0
    base_returned = base_exact = 0

    for case in cases:
        genre = case["genre"]
        filtered = retriever.search(case["query"], top_k=case["top_k"], filters={"genres": [genre]})
        baseline = retriever.search(case["query"], top_k=case["top_k"])

        def exact(hit: Any) -> bool:
            return genre in hit.movie.genres

        def loose(hit: Any) -> bool:
            return any(genre == g or genre in g or g in genre for g in hit.movie.genres)

        n_returned = len(filtered.hits)
        n_exact = sum(1 for h in filtered.hits if exact(h))
        n_loose = sum(1 for h in filtered.hits if loose(h))
        n_base = len(baseline.hits)
        n_base_exact = sum(1 for h in baseline.hits if exact(h))

        micro_returned += n_returned
        micro_exact += n_exact
        micro_loose += n_loose
        base_returned += n_base
        base_exact += n_base_exact

        row = {
            "genre": genre,
            "query": case["query"],
            "top_k": case["top_k"],
            "eligible_corpus": case["eligible_corpus"],
            "returned": n_returned,
            "exact_match": n_exact,
            "exact_precision": common.ratio(n_exact, n_returned),
            "loose_match": n_loose,
            "loose_precision": common.ratio(n_loose, n_returned),
            "applied_filters": str(filtered.applied_filters),
            "ignored_filters": str(filtered.ignored_filters),
            "baseline_returned": n_base,
            "baseline_exact": n_base_exact,
            "baseline_exact_precision": common.ratio(n_base_exact, n_base),
        }
        rows.append(row)
        print(
            f"[2] genre={genre:3s} 过滤后 {n_returned:2d} 条 / 精确 {n_exact:2d} "
            f"({_pct(row['exact_precision'])})  无过滤基线 {_pct(row['baseline_exact_precision'])}"
        )

    summary = {
        "cases": len(cases),
        "micro": {
            "returned": micro_returned,
            "exact_match": micro_exact,
            "exact_precision": common.ratio(micro_exact, micro_returned),
            "loose_match": micro_loose,
            "loose_precision": common.ratio(micro_loose, micro_returned),
        },
        "baseline": {
            "returned": base_returned,
            "exact_match": base_exact,
            "exact_precision": common.ratio(base_exact, base_returned),
        },
        "macro_exact_precision": common.mean_or_none([r["exact_precision"] for r in rows if r["exact_precision"] is not None]),
        "all_filters_applied": all(r["ignored_filters"] == "[]" for r in rows),
    }
    return rows, summary


def _pct(value: float | None) -> str:
    return "无样本" if value is None else f"{value * 100:.2f}%"


def run(run_dir: Path, engine: Any | None = None, top_k: int = 5) -> dict[str, Any]:
    common.setup_console()
    started = time.perf_counter()

    if engine is None:
        from movie_rag.config import load_settings
        from movie_rag.engine import RagEngine

        engine = RagEngine(load_settings())

    retriever = engine.retriever(top_k=top_k)
    fact = common.load_dataset(common.DS_FACT)
    summary = common.load_dataset(common.DS_SUMMARY)
    oos = common.load_dataset(common.DS_OOS)
    genre = common.load_dataset(common.DS_GENRE)

    print(f"\n[2] 阈值扫描 0.20-0.60（步长 0.05），top_k={top_k}，域外问题 {len(oos['items'])} 条")
    rows, recommendation, leak_examples = _scan_thresholds(
        retriever,
        {"fact": fact["items"], "summary": summary["items"]},
        oos["items"],
        top_k,
    )
    curve_s = time.perf_counter() - started

    genre_started = time.perf_counter()
    print(f"\n[2] 类型过滤精确率，{len(genre['items'])} 个类型用例")
    genre_rows, genre_summary = _genre_scan(retriever, genre["items"])
    genre_s = time.perf_counter() - genre_started
    elapsed = time.perf_counter() - started

    threshold_payload = {
        "layer": 2,
        "title": "min_similarity 阈值扫描",
        "status": "executed",
        "executed_at": common.now_iso(),
        "config": {
            "thresholds": THRESHOLDS,
            "top_k": top_k,
            "fact_set": common.DS_FACT,
            "summary_set": common.DS_SUMMARY,
            "oos_set": common.DS_OOS,
            "data": common.data_fingerprint(),
            "index": common.index_fingerprint(),
        },
        "method": {
            "true_hit": "目标影片是否出现在返回的 top_k 中",
            "oos_leak": "域外问题是否至少返回 1 条结果（有返回即视为漏网，交给生成层判断）",
            "two_true_sets": "事实题含片名偏易，短评题不含片名偏难，两套同时报告",
        },
        "curve": rows,
        "recommendation": recommendation,
        "oos_leaked_examples": leak_examples,
        "timings": {"threshold_scan_s": round(curve_s, 3), "genre_scan_s": round(genre_s, 3)},
        "files": ["layer2_threshold_curve.csv", "layer2_threshold.json"],
    }

    genre_payload = {
        "layer": 2,
        "title": "genres 过滤精确率",
        "status": "executed",
        "executed_at": common.now_iso(),
        "config": {
            "cases": len(genre["items"]),
            "top_k_per_case": sorted({c["top_k"] for c in genre["items"]}),
            "data": common.data_fingerprint(),
        },
        "denominator_notes": genre["meta"]["denominator_notes"],
        "meta": {
            "total_movies": genre["meta"]["total_movies"],
            "movies_with_genres": genre["meta"]["movies_with_genres"],
            "movies_without_genres": genre["meta"]["movies_without_genres"],
        },
        "method": {
            "exact_match": "返回影片的 genres 中含过滤词（精确包含，用 movies.json 独立校验）",
            "loose_match": "过滤实现使用 OR 包含语义，这里同样统计宽松口径，两者并报",
            "baseline": "同一查询不加 genres 过滤的 top_k 结果，用于说明过滤带来的纯度变化",
        },
        "cases": genre_rows,
        "summary": genre_summary,
        "timings": {"genre_scan_s": round(genre_s, 3)},
        "files": ["layer2_genre_precision.csv", "layer2_genre_precision.json"],
    }

    common.write_csv(run_dir / "layer2_threshold_curve.csv", rows, list(rows[0].keys()))
    common.write_json(run_dir / "layer2_threshold.json", threshold_payload)
    common.write_csv(run_dir / "layer2_genre_precision.csv", genre_rows, list(genre_rows[0].keys()))
    common.write_json(run_dir / "layer2_genre_precision.json", genre_payload)

    micro = genre_summary["micro"]
    print(
        f"\n[2] 类型过滤 micro 精确率 {_pct(micro['exact_precision'])}"
        f"（{micro['exact_match']}/{micro['returned']}），"
        f"无过滤基线 {_pct(genre_summary['baseline']['exact_precision'])}"
    )
    if recommendation["threshold"] is not None:
        print(f"[2] 建议阈值 {recommendation['threshold']:.2f}（该档域外漏网率 0，事实命中率最高）")
    else:
        print(
            f"[2] 0.20-0.60 内没有域外漏网率为 0 的档位；"
            f"最低漏网在 {recommendation['lowest_leak_threshold']:.2f}"
            f"（{_pct(recommendation['lowest_leak_rate'])}）"
        )
    print(f"[2] 耗时 {elapsed:.2f}s，CSV/JSON 已写入 {run_dir.name}/")

    return {
        "layer": 2,
        "status": "executed",
        "metrics": {
            "curve": rows,
            "recommendation": recommendation,
            "genre": genre_summary,
        },
        "timings": {
            "retrieval_s": round(elapsed, 3),
            "generation_s": 0.0,
            "end_to_end_s": round(elapsed, 3),
        },
        "files": threshold_payload["files"] + genre_payload["files"],
    }


def main() -> int:
    common.setup_console()
    parser = argparse.ArgumentParser(description="第 2 层：阈值扫描与类型过滤评测")
    parser.add_argument("--out", help="复用已有 run 目录")
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    run_dir = common.create_run_dir(tag="layer2", reuse=args.out)
    run(run_dir, top_k=args.top_k)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
