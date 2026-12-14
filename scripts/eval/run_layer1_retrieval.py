"""第 1 层：检索准确率（零成本，不需要 API Key）。

两个口径同时报告，避免“片名即查询”的自证问题：
- lookup ：查询=片名，属于答案泄漏的上界口径；
- summary：查询=豆瓣短评（不含片名），是更严格的语义口径。

指标：Hit@1、Hit@5、MRR@5，外加耗时与空结果率。全量参与，不抽样。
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


def _eval_protocol(retriever: Any, items: list[dict[str, Any]], top_k: int) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    ranks: list[int | None] = []
    latencies: list[float] = []
    top1_scores: list[float] = []
    rows: list[dict[str, Any]] = []

    for item in items:
        started = time.perf_counter()
        result = retriever.search(item["query"], top_k=top_k, min_similarity=0.0)
        elapsed = time.perf_counter() - started
        latencies.append(elapsed)

        titles = [hit.movie.title for hit in result.hits]
        rank = next((i + 1 for i, title in enumerate(titles) if title in item["expected_titles"]), None)
        ranks.append(rank)
        if result.hits:
            top1_scores.append(float(result.hits[0].score))
        rows.append(
            {
                "qid": item["qid"],
                "title": item["title"],
                "query": item["query"],
                "rank": rank,
                "hit_at_1": rank == 1,
                "hit_at_5": rank is not None and rank <= top_k,
                "returned": len(titles),
                "top1_title": titles[0] if titles else "",
                "top1_similarity": round(float(result.hits[0].score), 4) if result.hits else None,
                "query_chars": len(item["query"]),
            }
        )

    n = len(ranks)
    metrics = {
        "n": n,
        "hit_at_1": common.ratio(sum(1 for r in ranks if r == 1), n),
        "hit_at_5": common.ratio(sum(1 for r in ranks if r is not None and r <= top_k), n),
        "mrr_at_5": common.mean_or_none([1.0 / r for r in ranks if r is not None]),
        "empty_result_rate": common.ratio(sum(1 for r in ranks if r is None), n),
        "top1_similarity_mean": common.mean_or_none(top1_scores),
        "top1_similarity_min": round(min(top1_scores), 4) if top1_scores else None,
        "latency": common.latency_stats(latencies),
    }
    return metrics, rows


def run(run_dir: Path, engine: Any | None = None, top_k: int = 5, limit: int | None = None) -> dict[str, Any]:
    common.setup_console()
    started = time.perf_counter()

    if engine is None:
        from movie_rag.config import load_settings
        from movie_rag.engine import RagEngine

        engine = RagEngine(load_settings())

    retriever = engine.retriever(top_k=top_k)
    bundle = engine.bundle

    protocols: dict[str, Any] = {}
    all_rows: list[dict[str, Any]] = []
    for name, ds_name in (("lookup", common.DS_LOOKUP), ("summary", common.DS_SUMMARY)):
        dataset = common.load_dataset(ds_name)
        items = dataset["items"][: limit or None]
        metrics, rows = _eval_protocol(retriever, items, top_k)
        for row in rows:
            row["protocol"] = name
        all_rows.extend(rows)
        protocols[name] = {
            "dataset": ds_name,
            "construction": dataset["meta"]["construction"],
            "caveats": dataset["meta"]["caveats"],
            "metrics": metrics,
        }

    leakage = sum(1 for movie, text in zip(bundle.movies, bundle.texts) if f"《{movie.title}》" in text)
    elapsed = time.perf_counter() - started

    payload = {
        "layer": 1,
        "title": "检索准确率（Hit@1 / Hit@5 / MRR@5）",
        "status": "executed",
        "executed_at": common.now_iso(),
        "config": {
            "top_k": top_k,
            "min_similarity": 0.0,
            "query_prefix": engine.settings.query_prefix,
            "embed_model": engine.settings.embed_model,
            "index": common.index_fingerprint(),
            "data": common.data_fingerprint(),
            "limit": limit,
        },
        "method": {
            "ground_truth": "每部电影的片名就是它自己的答案（片名在 250 条中唯一）",
            "lookup": "查询=片名；知识块以《片名》开头，存在答案泄漏，属于上界口径",
            "summary": "查询=该片豆瓣短评且已剔除片名；只能靠语义召回，属于更严格口径",
            "why_two_protocols": "只报片名查询会自证；只报短评查询又受弱标签拖累。两个口径分开报，不合并成单一数字",
            "mrr": "MRR@5：命中排名取倒数，未命中记 0，再取平均",
        },
        "leakage_audit": {
            "chunks_total": len(bundle.texts),
            "chunks_containing_own_title": leakage,
            "note": "知识块文本由 build_chunk_text 生成，片名固定放在最前，因此片名查询必然容易命中",
        },
        "protocols": protocols,
        "timings": {"retrieval_s": round(elapsed, 3), "generation_s": 0.0, "end_to_end_s": round(elapsed, 3)},
        "files": ["layer1_retrieval.json", "layer1_per_query.jsonl"],
    }

    common.write_json(run_dir / "layer1_retrieval.json", payload)
    common.write_jsonl(run_dir / "layer1_per_query.jsonl", all_rows)

    for name in ("lookup", "summary"):
        m = protocols[name]["metrics"]
        print(
            f"[1] {name:7s} n={m['n']:3d}  Hit@1={_pct(m['hit_at_1'])}  Hit@5={_pct(m['hit_at_5'])}  "
            f"MRR@5={_num(m['mrr_at_5'])}  空结果={_pct(m['empty_result_rate'])}  "
            f"平均 {_num(m['latency']['mean_ms'])}ms"
        )
    print(f"[1] 耗时 {elapsed:.2f}s，结果写入 {run_dir.name}/layer1_retrieval.json")

    return {
        "layer": 1,
        "status": "executed",
        "metrics": {name: protocols[name]["metrics"] for name in protocols},
        "timings": payload["timings"],
        "files": payload["files"],
    }


def _pct(value: float | None) -> str:
    return "无样本" if value is None else f"{value * 100:.2f}%"


def _num(value: float | None) -> str:
    return "无样本" if value is None else f"{value:.4f}"


def main() -> int:
    common.setup_console()
    parser = argparse.ArgumentParser(description="第 1 层：检索准确率评测")
    parser.add_argument("--out", help="复用已有 run 目录（默认新建 results/<时间戳>_layer1）")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--limit", type=int, default=None, help="调试用：每个口径只跑前 N 条")
    args = parser.parse_args()

    run_dir = common.create_run_dir(tag="layer1", reuse=args.out)
    run(run_dir, top_k=args.top_k, limit=args.limit)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
