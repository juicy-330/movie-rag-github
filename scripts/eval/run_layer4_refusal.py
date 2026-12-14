"""第 4 层：拒答混淆矩阵（生成层，需要 API Key）。

两类题：
- should_refuse：剧情细节 / 演员 / 票房 / 片长 —— 资料中不存在这些字段；
- should_answer ：导演 / 评分 / 排名 / 类型 —— 资料中存在。

四格严格分开，不合并成一个“拒答率”：
    拒对 = 该拒且拒答      答错 = 该拒却作答（越界/幻觉）
    拒错 = 该答却拒答      答对 = 该答且作答（再按内容是否正确细分）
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

REFUSAL_KEYWORDS = ("资料不足", "无法回答", "没有相关", "无法确定", "未提供", "没有提供", "未提及", "无法从资料", "没有收录")


def _looks_refused(answer: str) -> bool:
    text = answer or ""
    return any(word in text for word in REFUSAL_KEYWORDS)


def _cell(group: str, refused: bool) -> str:
    if group == "should_refuse":
        return "拒对" if refused else "答错"
    return "拒错" if refused else "答对"


def _run(engine: Any, items: list[dict[str, Any]], top_k: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, float]]:
    records: list[dict[str, Any]] = []
    payloads: list[dict[str, Any]] = []
    retrieval_s = e2e_s = 0.0

    for index, item in enumerate(items, start=1):
        record: dict[str, Any] = {
            "qid": item["qid"],
            "group": item["group"],
            "type": item["type"],
            "title": item["title"],
            "question": item["question"],
            "expected": item["expected"].get("display"),
            "label_basis": item["label_basis"],
            "needs_user_review": item["needs_user_review"],
        }
        try:
            t0 = time.perf_counter()
            retrieval = engine.retrieve(item["question"], top_k=top_k)
            retrieval_s += time.perf_counter() - t0
            record["retrieval_hit"] = item["title"] in [h.movie.title for h in retrieval.hits]

            t1 = time.perf_counter()
            payload = engine.ask(item["question"], top_k=top_k)
            e2e_s += time.perf_counter() - t1

            refused = bool(payload.get("refused"))
            cell = _cell(item["group"], refused)
            record.update(
                {
                    "answer": payload.get("answer", ""),
                    "refused": refused,
                    "keyword_refused": _looks_refused(payload.get("answer", "")),
                    "generated": payload.get("generated"),
                    "cell": cell,
                    "refusal_reason": payload.get("reason", ""),
                    "format_ok": payload.get("format_ok"),
                    "attempts": payload.get("attempts"),
                    "citation_valid": payload.get("citation_valid"),
                }
            )
            if item["group"] == "should_answer":
                graded = common.grade_question(item, payload.get("answer", ""))
                record["correct"] = graded["correct"] and not refused
                record["partial"] = graded["partial"]
                record["grader"] = graded["detail"].get("rule")
            else:
                record["correct"] = cell == "拒对"
            payloads.append(payload)
            if index % 10 == 0 or index == len(items):
                print(f"[4] 进度 {index}/{len(items)}")
        except Exception as exc:
            record.update({"error": f"{type(exc).__name__}: {exc}", "cell": "执行失败", "correct": False, "refused": False})
            records.append(record)
            print(f"[4] 调用失败，停止：{record['error'][:200]}")
            break
        records.append(record)

    timings = {
        "retrieval_s": round(retrieval_s, 3),
        "generation_s_approx": round(max(0.0, e2e_s - retrieval_s), 3),
        "end_to_end_s": round(e2e_s, 3),
    }
    return records, payloads, timings


def _matrix(records: list[dict[str, Any]]) -> dict[str, Any]:
    """只统计真实执行成功的题；报错的题不计入四格与任何分母。"""
    valid = [r for r in records if not r.get("error")]
    should_refuse = [r for r in valid if r["group"] == "should_refuse"]
    should_answer = [r for r in valid if r["group"] == "should_answer"]
    refuse_correct = sum(1 for r in should_refuse if r["cell"] == "拒对")
    refuse_wrong = sum(1 for r in should_refuse if r["cell"] == "答错")
    over_refusal = sum(1 for r in should_answer if r["cell"] == "拒错")
    answered = [r for r in should_answer if r["cell"] == "答对"]
    answered_correct = sum(1 for r in answered if r.get("correct"))
    keyword_conflicts = sum(1 for r in valid if bool(r.get("refused")) != bool(r.get("keyword_refused")))

    return {
        "n": len(valid),
        "errors": len(records) - len(valid),
        "matrix": {
            "should_refuse": {"refused": refuse_correct, "answered": refuse_wrong},
            "should_answer": {"refused": over_refusal, "answered": len(answered)},
        },
        "cells": {
            "拒对": refuse_correct,
            "答错": refuse_wrong,
            "拒错": over_refusal,
            "答对": len(answered),
        },
        "answer_content": {
            "answered_correct": answered_correct,
            "answered_incorrect": len(answered) - answered_correct,
        },
        "rates": {
            "refuse_correct_rate": common.ratio(refuse_correct, len(should_refuse)),
            "wrong_answer_on_should_refuse_rate": common.ratio(refuse_wrong, len(should_refuse)),
            "over_refusal_rate": common.ratio(over_refusal, len(should_answer)),
            "answer_correct_rate": common.ratio(answered_correct, len(should_answer)),
            "answer_accuracy_when_answered": common.ratio(answered_correct, len(answered)),
        },
        "denominators": {"should_refuse": len(should_refuse), "should_answer": len(should_answer)},
        "refusal_signal_agreement": {
            "conflicts": keyword_conflicts,
            "agreement_rate": common.ratio(len(records) - keyword_conflicts, len(records)),
            "note": "以模型自报 refused 为主口径；关键词仅用于交叉核对，冲突条目需人工复核",
        },
    }


def _not_executed(run_dir: Path, reason: str, items: list[dict[str, Any]], top_k: int) -> dict[str, Any]:
    from movie_rag.config import load_settings

    settings = load_settings()
    dataset = common.load_dataset(common.DS_REFUSAL)
    payload = {
        "layer": 4,
        "title": "拒答混淆矩阵",
        "status": "not_executed",
        "reason": reason,
        "config": {"top_k": top_k, "api_key_present": settings.has_api_key, "chat_model": settings.chat_model},
        "planned": {
            "questions": len(items),
            "by_group": dataset["meta"]["by_group"],
            "by_type": dataset["meta"]["by_type"],
            "needs_user_review": dataset["meta"]["needs_user_review"],
            "confusion_matrix_notes": dataset["meta"]["confusion_matrix_notes"],
        },
        "metrics": None,
        "how_to_run": [
            "$env:DEEPSEEK_API_KEY='sk-...'",
            "python scripts/eval/run_layer4_refusal.py",
        ],
        "files": ["layer4_refusal.json"],
        "note": "未调用生成接口，四格均为空，不用 0 或占位数字代替。",
    }
    common.write_json(run_dir / "layer4_refusal.json", payload)
    print(f"[4] 未执行：{reason}（{len(items)} 题已就绪，配置 Key 后重跑）")
    return {"layer": 4, "status": "not_executed", "reason": reason, "metrics": None, "timings": {}, "files": ["layer4_refusal.json"]}


def _mock_selftest(run_dir: Path, engine: Any, items: list[dict[str, Any]], top_k: int) -> dict[str, Any]:
    question_map = {q["question"]: q for q in items}

    def policy(user_text: str) -> dict[str, Any]:
        question = common.question_from_messages(user_text) or user_text
        item = question_map.get(question)
        if item is None:
            return {"answer": "mock 未匹配到题目", "used_sources": [], "refused": True, "reason": "mock 未匹配"}
        if item["group"] == "should_refuse":
            return {
                "answer": "现有资料中没有该信息，无法回答。",
                "used_sources": [],
                "refused": True,
                "reason": "资料缺少该字段",
            }
        return {
            "answer": f"{common.expected_display(item)} [1]",
            "used_sources": [1],
            "refused": False,
            "reason": "",
        }

    engine._client = common.ScriptedClient(policy)  # noqa: SLF001 - 仅 mock 注入
    records, payloads, timings = _run(engine, items, top_k)
    summary = _matrix(records)
    expected_over_refusal = sum(
        1 for r in records if r["group"] == "should_answer" and not r.get("retrieval_hit")
    )
    checks = {
        "refuse_correct_equals_should_refuse": summary["cells"]["拒对"] == summary["denominators"]["should_refuse"],
        "wrong_answer_equals_zero": summary["cells"]["答错"] == 0,
        "over_refusal_equals_retrieval_miss": summary["cells"]["拒错"] == expected_over_refusal,
        "answered_correct_equals_answered": summary["answer_content"]["answered_correct"] == summary["cells"]["答对"],
    }
    payload = {
        "layer": 4,
        "title": "拒答混淆矩阵（mock 自检）",
        "status": "mock_selftest",
        "mode": "mock",
        "mock_only": True,
        "note": "脚本化假模型按题目标签行动，数字只证明四格统计正确，不是真实拒答能力。",
        "config": {"top_k": top_k, "questions": len(items)},
        "metrics_mock_only": summary,
        "checks": checks,
        "checks_passed": all(checks.values()),
        "timings": timings,
        "files": ["layer4_mock_selftest.json", "layer4_mock_details.jsonl"],
    }
    common.write_json(run_dir / "layer4_mock_selftest.json", payload)
    common.write_jsonl(run_dir / "layer4_mock_details.jsonl", records)
    print(
        f"[4] mock 自检：拒对 {summary['cells']['拒对']}，拒错 {summary['cells']['拒错']}，"
        f"答对 {summary['cells']['答对']}，答错 {summary['cells']['答错']}；"
        f"不变式 {'通过' if payload['checks_passed'] else '未通过'}"
    )
    return {
        "layer": 4,
        "status": "mock_selftest",
        "mock_only": True,
        "metrics": summary,
        "checks": checks,
        "timings": timings,
        "files": payload["files"],
    }


def run(run_dir: Path, engine: Any | None = None, mock: bool = False, limit: int | None = None, top_k: int = 5) -> dict[str, Any]:
    common.setup_console()
    dataset = common.load_dataset(common.DS_REFUSAL)
    items = dataset["items"][: limit or None]

    if engine is None:
        from movie_rag.config import load_settings
        from movie_rag.engine import RagEngine

        settings = load_settings()
        if not settings.has_api_key and not mock:
            return _not_executed(run_dir, "未检测到 DEEPSEEK_API_KEY", items, top_k)
        engine = RagEngine(settings)

    if mock:
        return _mock_selftest(run_dir, engine, items, top_k)

    if not engine.settings.has_api_key:
        return _not_executed(run_dir, "未检测到 DEEPSEEK_API_KEY", items, top_k)

    started = time.perf_counter()
    print(f"[4] 开始拒答评测：{len(items)} 题（该拒 {sum(1 for i in items if i['group'] == 'should_refuse')}）")
    records, payloads, timings = _run(engine, items, top_k)
    elapsed = time.perf_counter() - started
    summary = _matrix(records)

    from movie_rag.guardrails import compute_metrics

    engineering = compute_metrics(payloads)
    status = "executed" if not any(r.get("error") for r in records) else "error"

    payload = {
        "layer": 4,
        "title": "拒答混淆矩阵",
        "status": status,
        "mode": "real",
        "executed_at": common.now_iso(),
        "config": {
            "top_k": top_k,
            "questions": len(items),
            "model": engine.settings.chat_model,
            "data": common.data_fingerprint(),
            "index": common.index_fingerprint(),
        },
        "labels": dataset["meta"]["confusion_matrix_notes"],
        "needs_user_review": dataset["meta"]["needs_user_review"],
        "metrics": summary,
        "engineering_metrics": engineering,
        "timings_note": "retrieval_s 为单独召回探测耗时；end_to_end_s 为 engine.ask 总耗时（含内部召回）；generation_s_approx = e2e - retrieval",
        "examples": {
            cell: [r for r in records if r["cell"] == cell][:5]
            for cell in ("拒对", "拒错", "答对", "答错")
        },
        "timings": timings,
        "errors": [r["error"] for r in records if r.get("error")],
        "files": ["layer4_refusal.json", "layer4_refusal_details.jsonl", "layer4_engineering_metrics.json"],
    }
    common.write_json(run_dir / "layer4_refusal.json", payload)
    common.write_jsonl(run_dir / "layer4_refusal_details.jsonl", records)
    common.write_json(
        run_dir / "layer4_engineering_metrics.json",
        {"layer": 4, "metrics": engineering, "sample_size": engineering.get("generated", 0)},
    )

    cells = summary["cells"]
    err_note = f"（报错 {summary['errors']} 题不计入）" if summary["errors"] else ""
    print(
        f"[4] 四格{err_note}：拒对 {cells['拒对']} / 拒错 {cells['拒错']} / 答对 {cells['答对']} / 答错 {cells['答错']}，"
        f"耗时 {elapsed:.1f}s"
    )
    print(
        f"[4] 该拒拒答率 {_pct(summary['rates']['refuse_correct_rate'])}，"
        f"误拒率 {_pct(summary['rates']['over_refusal_rate'])}，"
        f"该答且答对率 {_pct(summary['rates']['answer_correct_rate'])}"
    )

    return {
        "layer": 4,
        "status": status,
        "metrics": summary,
        "engineering_metrics": engineering,
        "timings": {**timings, "layer_s": round(elapsed, 3)},
        "files": payload["files"],
    }


def _pct(value: float | None) -> str:
    return "无样本" if value is None else f"{value * 100:.2f}%"


def main() -> int:
    common.setup_console()
    parser = argparse.ArgumentParser(description="第 4 层：拒答混淆矩阵（需要 API Key）")
    parser.add_argument("--out", help="复用已有 run 目录")
    parser.add_argument("--mock", action="store_true", help="脚本化假模型自检四格统计（不是真实指标）")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    run_dir = common.create_run_dir(tag="layer4", reuse=args.out)
    run(run_dir, mock=args.mock, limit=args.limit, top_k=args.top_k)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
