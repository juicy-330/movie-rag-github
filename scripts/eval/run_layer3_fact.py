"""第 3 层：事实题集与准确率（生成层，必须配置 DEEPSEEK_API_KEY 才有真实数字）。

题目：50 部电影 × 导演/评分/排名 = 150 题，答案取自 movies.json。
判分：数字题精确匹配，人名题允许中英文包含匹配。
本机无 Key 时只做“空跑”：校验数据集、打印计划、落盘 status=not_executed，不产生任何指标数字。
`--mock` 用脚本化假模型验证判分与链路，结果标记为 mock_only，不能当作真实准确率。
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


def _summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    """只统计真实执行成功的题；报错的题不计入任何分母。"""
    valid = [r for r in records if not r.get("error")]
    n = len(valid)
    correct = sum(1 for r in valid if r["correct"])
    answered = [r for r in valid if not r["refused"]]
    per_type: dict[str, Any] = {}
    for qtype in ("director", "rating", "rank"):
        group = [r for r in valid if r["type"] == qtype]
        per_type[qtype] = {
            "n": len(group),
            "accuracy": common.ratio(sum(1 for r in group if r["correct"]), len(group)),
            "retrieval_hit_rate": common.ratio(sum(1 for r in group if r.get("retrieval_hit")), len(group)),
        }
    return {
        "n": n,
        "errors": len(records) - n,
        "accuracy": common.ratio(correct, n),
        "correct": correct,
        "answered": len(answered),
        "answered_accuracy": common.ratio(sum(1 for r in answered if r["correct"]), len(answered)),
        "refusal_rate": common.ratio(n - len(answered), n),
        "retrieval_hit_rate": common.ratio(sum(1 for r in valid if r.get("retrieval_hit")), n),
        "per_type": per_type,
    }


def _run_questions(engine: Any, questions: list[dict[str, Any]], top_k: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, float]]:
    records: list[dict[str, Any]] = []
    payloads: list[dict[str, Any]] = []
    retrieval_s = e2e_s = 0.0

    for index, item in enumerate(questions, start=1):
        record: dict[str, Any] = {
            "qid": item["qid"],
            "type": item["type"],
            "title": item["title"],
            "question": item["question"],
            "expected": item["expected"].get("display"),
        }
        try:
            t0 = time.perf_counter()
            retrieval = engine.retrieve(item["question"], top_k=top_k)
            retrieval_s += time.perf_counter() - t0
            record["retrieval_hit"] = item["title"] in [h.movie.title for h in retrieval.hits]
            record["retrieval_top1"] = retrieval.hits[0].movie.title if retrieval.hits else None

            t1 = time.perf_counter()
            payload = engine.ask(item["question"], top_k=top_k)
            e2e_s += time.perf_counter() - t1

            graded = common.grade_question(item, payload.get("answer", ""))
            record.update(
                {
                    "answer": payload.get("answer", ""),
                    "refused": bool(payload.get("refused")),
                    "refusal_reason": payload.get("reason", ""),
                    "correct": graded["correct"] and not payload.get("refused"),
                    "partial": graded["partial"],
                    "grader": graded["detail"].get("rule"),
                    "extracted": graded["detail"].get("extracted"),
                    "format_ok": payload.get("format_ok"),
                    "attempts": payload.get("attempts"),
                    "citation_valid": payload.get("citation_valid"),
                }
            )
            payloads.append(payload)
            if index % 10 == 0 or index == len(questions):
                print(f"[3] 进度 {index}/{len(questions)}")
        except Exception as exc:  # 鉴权/余额/网络问题都记录后终止，不伪造指标
            record.update({"error": f"{type(exc).__name__}: {exc}", "correct": False, "refused": False})
            records.append(record)
            print(f"[3] 调用失败，停止：{record['error'][:200]}")
            break
        records.append(record)

    # engine.ask 内部也做了一次召回，这里把“单独召回探测”的耗时从端到端里扣掉，得到近似生成耗时
    approx_generation = max(0.0, e2e_s - retrieval_s)
    timings = {
        "retrieval_s": round(retrieval_s, 3),
        "generation_s_approx": round(approx_generation, 3),
        "end_to_end_s": round(e2e_s, 3),
    }
    return records, payloads, timings


def _not_executed(run_dir: Path, reason: str, questions: list[dict[str, Any]], top_k: int) -> dict[str, Any]:
    from movie_rag.config import load_settings

    settings = load_settings()
    payload = {
        "layer": 3,
        "title": "事实题集准确率",
        "status": "not_executed",
        "reason": reason,
        "executed_at": None,
        "config": {
            "top_k": top_k,
            "api_key_present": settings.has_api_key,
            "chat_model": settings.chat_model,
            "base_url": settings.base_url,
            "data": common.data_fingerprint(),
        },
        "planned": {
            "questions": len(questions),
            "by_type": {t: sum(1 for q in questions if q["type"] == t) for t in ("director", "rating", "rank")},
            "estimated_calls": len(questions),
        },
        "metrics": None,
        "grading": common.load_dataset(common.DS_FACT)["meta"].get("grading_notes"),
        "how_to_run": [
            "$env:DEEPSEEK_API_KEY='sk-...'",
            "python scripts/eval/run_layer3_fact.py",
            "或：python scripts/eval/run_all.py --layers 3,4,5",
        ],
        "files": ["layer3_fact.json"],
        "note": "未调用生成接口，因此没有任何准确率数字；空跑只验证数据集与落盘链路。",
    }
    common.write_json(run_dir / "layer3_fact.json", payload)
    print(f"[3] 未执行：{reason}（{len(questions)} 题已就绪，配置 Key 后重跑）")
    return {"layer": 3, "status": "not_executed", "reason": reason, "metrics": None, "timings": {}, "files": ["layer3_fact.json"]}


def _mock_selftest(run_dir: Path, engine: Any, questions: list[dict[str, Any]], top_k: int) -> dict[str, Any]:
    question_map = {q["question"]: q for q in questions}

    def policy(user_text: str) -> dict[str, Any]:
        question = common.question_from_messages(user_text) or user_text
        item = question_map.get(question)
        if item is None:
            return {"answer": "mock 未匹配到题目", "used_sources": [], "refused": True, "reason": "mock 未匹配"}
        return {
            "answer": f"{common.expected_display(item)} [1]",
            "used_sources": [1],
            "refused": False,
            "reason": "",
        }

    engine._client = common.ScriptedClient(policy)  # noqa: SLF001 - 仅 mock 注入
    records, payloads, timings = _run_questions(engine, questions, top_k)
    metrics = _summarize(records)
    hit_records = [r for r in records if r.get("retrieval_hit")]
    checks = {
        "answered_equals_retrieval_hit": len(hit_records) == metrics["answered"],
        "accuracy_on_retrieval_hit_is_1": common.ratio(sum(1 for r in hit_records if r["correct"]), len(hit_records)) == 1.0,
        "overall_accuracy_equals_retrieval_hit_rate": metrics["accuracy"] == metrics["retrieval_hit_rate"],
    }
    payload = {
        "layer": 3,
        "title": "事实题准确率（mock 自检）",
        "status": "mock_selftest",
        "mode": "mock",
        "mock_only": True,
        "note": "脚本化假模型直接回答标准答案，这里的数字只证明判分与链路可用，不是模型能力指标。",
        "config": {"top_k": top_k, "questions": len(questions), "data": common.data_fingerprint()},
        "metrics_mock_only": metrics,
        "checks": checks,
        "checks_passed": all(checks.values()),
        "timings": timings,
        "files": ["layer3_mock_selftest.json", "layer3_mock_details.jsonl"],
    }
    common.write_json(run_dir / "layer3_mock_selftest.json", payload)
    common.write_jsonl(run_dir / "layer3_mock_details.jsonl", records)
    print(
        f"[3] mock 自检：整体准确率 {metrics['accuracy']}（检索命中 {metrics['retrieval_hit_rate']}），"
        f"判分不变式 {'通过' if payload['checks_passed'] else '未通过'}"
    )
    return {
        "layer": 3,
        "status": "mock_selftest",
        "mock_only": True,
        "metrics": metrics,
        "checks": checks,
        "timings": timings,
        "files": payload["files"],
    }


def run(run_dir: Path, engine: Any | None = None, mock: bool = False, limit: int | None = None, top_k: int = 5) -> dict[str, Any]:
    common.setup_console()
    dataset = common.load_dataset(common.DS_FACT)
    questions = dataset["items"][: limit or None]

    if engine is None:
        from movie_rag.config import load_settings
        from movie_rag.engine import RagEngine

        settings = load_settings()
        if not settings.has_api_key and not mock:
            return _not_executed(run_dir, "未检测到 DEEPSEEK_API_KEY", questions, top_k)
        engine = RagEngine(settings)

    if mock:
        return _mock_selftest(run_dir, engine, questions, top_k)

    if not engine.settings.has_api_key:
        return _not_executed(run_dir, "未检测到 DEEPSEEK_API_KEY", questions, top_k)

    started = time.perf_counter()
    print(f"[3] 开始事实题评测：{len(questions)} 题，model={engine.settings.chat_model}")
    records, payloads, timings = _run_questions(engine, questions, top_k)
    elapsed = time.perf_counter() - started
    metrics = _summarize(records)

    from movie_rag.guardrails import compute_metrics

    engineering = compute_metrics(payloads)
    status = "executed" if not any(r.get("error") for r in records) else "error"

    payload = {
        "layer": 3,
        "title": "事实题集准确率",
        "status": status,
        "mode": "real",
        "executed_at": common.now_iso(),
        "config": {
            "top_k": top_k,
            "questions": len(questions),
            "model": engine.settings.chat_model,
            "base_url": engine.settings.base_url,
            "data": common.data_fingerprint(),
            "index": common.index_fingerprint(),
        },
        "grading": dataset["meta"].get("grading_notes"),
        "metrics": metrics,
        "engineering_metrics": engineering,
        "timings": timings,
        "timings_note": "retrieval_s 为单独召回探测耗时；end_to_end_s 为 engine.ask 总耗时（含内部召回）；generation_s_approx = e2e - retrieval",
        "errors": [r["error"] for r in records if r.get("error")],
        "files": ["layer3_fact.json", "layer3_fact_details.jsonl", "layer3_engineering_metrics.json"],
    }
    common.write_json(run_dir / "layer3_fact.json", payload)
    common.write_jsonl(run_dir / "layer3_fact_details.jsonl", records)
    common.write_json(
        run_dir / "layer3_engineering_metrics.json",
        {"layer": 3, "metrics": engineering, "sample_size": engineering.get("generated", 0)},
    )

    err_note = f"，报错 {metrics['errors']} 题（不计入分母）" if metrics["errors"] else ""
    print(
        f"[3] 准确率 {_pct(metrics['accuracy'])}（{metrics['correct']}/{metrics['n']}）{err_note}，"
        f"检索命中率 {_pct(metrics['retrieval_hit_rate'])}，耗时 {elapsed:.1f}s"
    )
    for qtype, group in metrics["per_type"].items():
        print(f"[3]   {qtype:9s} 准确率 {_pct(group['accuracy'])}（n={group['n']}）")

    return {
        "layer": 3,
        "status": status,
        "metrics": metrics,
        "engineering_metrics": engineering,
        "timings": {**timings, "layer_s": round(elapsed, 3)},
        "files": payload["files"],
    }


def _pct(value: float | None) -> str:
    return "无样本" if value is None else f"{value * 100:.2f}%"


def main() -> int:
    common.setup_console()
    parser = argparse.ArgumentParser(description="第 3 层：事实题准确率评测（需要 API Key）")
    parser.add_argument("--out", help="复用已有 run 目录")
    parser.add_argument("--mock", action="store_true", help="用脚本化假模型自检判分逻辑（不是真实指标）")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    run_dir = common.create_run_dir(tag="layer3", reuse=args.out)
    run(run_dir, mock=args.mock, limit=args.limit, top_k=args.top_k)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
