"""把已有真实运行结果导出成 Ragas 可直接消费的数据集（不重跑生成）。

为什么需要这个脚本
------------------
`results/<run>/layer3_fact_details.jsonl` 与 `layer4_refusal_details.jsonl` 里只保存了
`retrieval_hit` / `retrieval_top1`（片名与布尔值），**没有保存每道题召回的上下文原文**。
Ragas 的 context_recall / context_precision / faithfulness 都要求 `contexts`，
所以本脚本只做两件事：

1) 对已经落盘的 `question` 重跑检索，把上下文补回来。调用参数与第 3/4 层完全一致
   （`engine.retrieve(question, top_k=5)`，无 filters，min_similarity=0），
   不调用大模型、不重新生成答案。
2) 逐题比对「重跑得到的 top1 / 是否命中」与原始明细。任何不一致都会写入
   `context_reproduction.json` 并让脚本以非零码退出——不会静默替换成新数据。

`answer` 一律取自原始明细文件；`ground_truth` 取自 `data/movies.json` 的真实字段
（导演/评分/排名/类型），该拒题使用统一的拒答表述并标注题型。

输出（默认写到 results/ragas_export/<时间戳>_<run_id>/）
--------------------------------------------------------
- ragas_factual.jsonl   150 条：第 3 层事实题（有真实 reference，可跑全套指标）
- ragas_refusal.jsonl    75 条：第 4 层拒答矩阵（45 该拒 + 30 该答）
- ragas_all.jsonl       225 条：上面两部分的并集（不推荐直接算总分，见 runner 说明）
- export_manifest.json  来源 run、文件哈希、字段口径、重复题统计
- context_reproduction.json 逐题还原校验结果

用法
----
    .\\.venv\\Scripts\\python.exe scripts\\ragas\\export_ragas_dataset.py
    .\\.venv\\Scripts\\python.exe scripts\\ragas\\export_ragas_dataset.py --run results/20261108_122750_withkey
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

RAGAS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = RAGAS_DIR.parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DEFAULT_RUN = "results/20261108_122750_withkey"
REFUSAL_GROUND_TRUTH = "资料不足，应拒绝回答"


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _sha16(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def _load_reference_tables() -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """返回 (movie_id -> Movie, movie_id -> movies.json 原始条目)。"""
    from movie_rag.data import load_movies

    data_path = PROJECT_ROOT / "data" / "movies.json"
    movies = {m.movie_id: m for m in load_movies(data_path)}
    raw = {str(item["url"]).rstrip("/").split("/")[-1]: item for item in json.loads(data_path.read_text(encoding="utf-8"))}
    return movies, raw


def _ground_truth(movie: Any, qtype: str, expected_value: Any) -> tuple[str, str]:
    """按字段口径生成 reference，返回 (ground_truth, reference_field)。"""
    if qtype == "director":
        names = "、".join(movie.directors) if movie.directors else str(expected_value)
        return names, "director"
    if qtype == "rating":
        return (f"{movie.rating:.1f}" if movie.rating is not None else str(expected_value)), "score"
    if qtype == "rank":
        return f"第 {movie.rank} 名", "rank"
    if qtype == "genre":
        return "、".join(movie.genres), "genres"
    raise ValueError(f"未知题型：{qtype}")


def _contexts(hits: list[Any]) -> list[str]:
    """逐条渲染召回块，与 build_messages 送进模型的文本完全一致。"""
    from movie_rag.prompt import _format_hit

    return [_format_hit(i, hit, 200) for i, hit in enumerate(hits, start=1)]


def build_rows(
    run_dir: Path,
    top_k: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    from movie_rag.config import load_settings
    from movie_rag.engine import RagEngine

    fact_details = _read_jsonl(run_dir / "layer3_fact_details.jsonl")
    refusal_details = _read_jsonl(run_dir / "layer4_refusal_details.jsonl")

    fact_ds = {item["qid"]: item for item in json.loads(
        (PROJECT_ROOT / "scripts/eval/datasets/fact_questions.json").read_text(encoding="utf-8")
    )["items"]}
    refusal_ds = {item["qid"]: item for item in json.loads(
        (PROJECT_ROOT / "scripts/eval/datasets/refusal_questions.json").read_text(encoding="utf-8")
    )["items"]}

    movies, raw = _load_reference_tables()
    engine = RagEngine(load_settings())

    rows: list[dict[str, Any]] = []
    reproduction: list[dict[str, Any]] = []

    def make_row(detail: dict[str, Any], item: dict[str, Any], split: str, origin: str) -> dict[str, Any]:
        movie = movies.get(str(item["movie_id"]))
        if movie is None:
            raise RuntimeError(f"{item['qid']} 在 movies.json 中找不到 movie_id={item['movie_id']}")

        if detail.get("group") == "should_refuse":
            truth, field = f"{REFUSAL_GROUND_TRUTH}（题型：{detail['type']}）", None
        elif detail["type"] in {"director", "rating", "rank", "genre"}:
            truth, field = _ground_truth(movie, detail["type"], item["expected"].get("value"))
        else:  # 理论不会走到，显式报错好过静默兜底
            raise ValueError(f"{detail['qid']} 题型 {detail['type']} 没有 reference 口径")

        result = engine.retrieve(detail["question"], top_k=top_k)
        hits = list(result.hits)
        ctxs = _contexts(hits)
        reproduced_top1 = hits[0].movie.title if hits else None
        titles = [h.movie.title for h in hits]

        if "retrieval_top1" in detail:
            original_top1 = detail["retrieval_top1"]
            top1_match = reproduced_top1 == original_top1
        else:
            original_top1 = None
            top1_match = None
        hit_match = (detail["title"] in titles) == bool(detail.get("retrieval_hit"))

        reproduction.append({
            "qid": detail["qid"],
            "origin": origin,
            "question": detail["question"],
            "original_top1": original_top1,
            "reproduced_top1": reproduced_top1,
            "top1_match": top1_match,
            "retrieval_hit_original": detail.get("retrieval_hit"),
            "retrieval_hit_reproduced": detail["title"] in titles,
            "hit_match": hit_match,
            "returned": len(hits),
        })

        return {
            "question": detail["question"],
            "answer": detail["answer"],
            "contexts": ctxs,
            "ground_truth": truth,
            # ---- 以下为溯源字段，runner 只取上面 4 列喂给 Ragas ----
            "qid": detail["qid"],
            "split": split,
            "group": detail.get("group") or ("answerable" if split == "factual" else "unknown"),
            "type": detail["type"],
            "title": detail["title"],
            "movie_id": str(item["movie_id"]),
            "reference_field": field,
            "reference_raw": raw.get(str(item["movie_id"]), {}).get(field) if field else None,
            "needs_user_review": bool(item.get("needs_user_review")),
            "origin_run": run_dir.name,
            "origin_file": origin,
            "context_source": "re_retrieved",
            "retrieval": {
                "top1": reproduced_top1,
                "titles": titles,
                "similarities": [round(float(h.score), 4) for h in hits],
            },
        }

    for detail in fact_details:
        rows.append(make_row(detail, fact_ds[detail["qid"]], "factual", "layer3_fact_details.jsonl"))
    refusal_rows = [
        make_row(detail, refusal_ds[detail["qid"]], "refusal", "layer4_refusal_details.jsonl")
        for detail in refusal_details
    ]

    fact_questions = {r["question"] for r in rows}
    overlap = [r["qid"] for r in refusal_rows if r["question"] in fact_questions]
    meta = {
        "factual": len(rows),
        "refusal": len(refusal_rows),
        "refusal_should_refuse": sum(1 for r in refusal_rows if r["group"] == "should_refuse"),
        "refusal_should_answer": sum(1 for r in refusal_rows if r["group"] == "should_answer"),
        "duplicate_question_qids": overlap,
        "duplicate_note": "第 4 层 should_answer 的题面与第 3 层重复（两次独立模型调用，答案可能不同）；合并评测会重复计权。",
    }
    return rows + refusal_rows, reproduction, meta


def main() -> int:
    parser = argparse.ArgumentParser(description="导出 Ragas 数据集（只重跑检索，不重跑生成）")
    parser.add_argument("--run", default=DEFAULT_RUN, help="已有结果目录（相对项目根或绝对路径）")
    parser.add_argument("--out", default=None, help="输出目录；默认 results/ragas_export/<时间戳>_<run_id>")
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    run_dir = Path(args.run)
    if not run_dir.is_absolute():
        run_dir = PROJECT_ROOT / run_dir
    if not run_dir.exists():
        print(f"[export] 结果目录不存在：{run_dir}")
        return 2

    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    bad = [k for k, v in manifest.get("layers", {}).items() if v.get("status") != "executed"]
    if bad:
        print(f"[export] 拒绝导出：层 {bad} 的 status 不是 executed")
        return 2

    rows, reproduction, meta = build_rows(run_dir, args.top_k)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.out) if args.out else PROJECT_ROOT / "results" / "ragas_export" / f"{stamp}_{run_dir.name}"
    if not out_dir.is_absolute():
        out_dir = PROJECT_ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    factual = [r for r in rows if r["split"] == "factual"]
    refusal = [r for r in rows if r["split"] == "refusal"]
    _write_jsonl(out_dir / "ragas_factual.jsonl", factual)
    _write_jsonl(out_dir / "ragas_refusal.jsonl", refusal)
    _write_jsonl(out_dir / "ragas_all.jsonl", rows)

    mismatches = [r for r in reproduction if r["top1_match"] is False or not r["hit_match"]]
    reproduction_payload = {
        "status": "ok" if not mismatches else "mismatch",
        "checked": len(reproduction),
        "top1_compared": sum(1 for r in reproduction if r["top1_match"] is not None),
        "top1_mismatch": sum(1 for r in reproduction if r["top1_match"] is False),
        "hit_mismatch": sum(1 for r in reproduction if not r["hit_match"]),
        "returned_not_top_k": sum(1 for r in reproduction if r["returned"] != args.top_k),
        "note": "contexts 是重跑检索还原的，不是原始 prompt 的落盘副本；本文件用于证明两次检索一致。",
        "items": reproduction,
    }
    (out_dir / "context_reproduction.json").write_text(
        json.dumps(reproduction_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    export_manifest = {
        "exported_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "source_run": run_dir.name,
        "source_files": {
            "layer3_fact_details.jsonl": _sha16(run_dir / "layer3_fact_details.jsonl"),
            "layer4_refusal_details.jsonl": _sha16(run_dir / "layer4_refusal_details.jsonl"),
            "data/movies.json": _sha16(PROJECT_ROOT / "data" / "movies.json"),
        },
        "retrieval_config": {
            "top_k": args.top_k,
            "filters": None,
            "min_similarity": 0.0,
            "index": manifest.get("index", {}),
        },
        "counts": meta,
        "ground_truth_rules": {
            "director": "movies.json director 字段按 / 拆分清洗后用「、」连接（与第 3 层判分口径一致）",
            "score": "movies.json score 字段格式化为一位小数",
            "rank": "movies.json rank 字段，输出「第 N 名」",
            "genres": "movies.json genres 字段用「、」连接",
            "should_refuse": f"统一表述「{REFUSAL_GROUND_TRUTH}」，并在括号内标注题型",
        },
        "context_source": "re_retrieved（原明细未保存上下文原文）",
        "reproduction": {k: v for k, v in reproduction_payload.items() if k != "items"},
        "files": ["ragas_factual.jsonl", "ragas_refusal.jsonl", "ragas_all.jsonl", "context_reproduction.json"],
    }
    (out_dir / "export_manifest.json").write_text(
        json.dumps(export_manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"[export] 输出目录：{out_dir}")
    print(f"[export] factual={len(factual)}  refusal={len(refusal)}  total={len(rows)}")
    print(
        f"[export] 检索还原校验：top1 不一致 {reproduction_payload['top1_mismatch']} 题，"
        f"命中不一致 {reproduction_payload['hit_mismatch']} 题，返回条数≠{args.top_k} "
        f"{reproduction_payload['returned_not_top_k']} 题"
    )
    print(f"[export] 重复题面（第 4 层该答题 vs 第 3 层）：{len(meta['duplicate_question_qids'])} 条")
    if mismatches:
        print("[export] 校验未通过，明细见 context_reproduction.json；数据已写出，但上下文不是原检索结果。")
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
