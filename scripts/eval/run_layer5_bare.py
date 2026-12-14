"""第 5 层：裸模型对照（生成层，需要 API Key）。

同一批 150 道事实题，不给任何召回资料，直接调模型回答，用与第 3 层完全相同的
判分器计算准确率，用于量化“RAG 到底带来了多少提升”。

与第 3 层的唯一差异是上下文：这里没有【资料】，也没有引用约束。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

EVAL_DIR = Path(__file__).resolve().parent
if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))

import common  # noqa: E402

BARE_SYSTEM = (
    "你是一个博学的电影知识助手。请直接回答用户关于电影的问题，"
    "答案要简短，只给结论，不要解释，不要输出 JSON。"
)
NO_ANSWER_MARKERS = ("不知道", "不清楚", "无法回答", "无法确定", "没有相关信息", "抱歉")


def _not_executed(run_dir: Path, reason: str, questions: list[dict[str, Any]]) -> dict[str, Any]:
    from movie_rag.config import load_settings

    settings = load_settings()
    payload = {
        "layer": 5,
        "title": "裸模型对照",
        "status": "not_executed",
        "reason": reason,
        "config": {"api_key_present": settings.has_api_key, "chat_model": settings.chat_model, "questions": len(questions)},
        "planned": {
            "questions": len(questions),
            "by_type": {t: sum(1 for q in questions if q["type"] == t) for t in ("director", "rating", "rank")},
            "estimated_calls": len(questions),
        },
        "method": "同一批事实题，不提供任何召回资料，直接调用模型回答，判分规则与第 3 层一致",
        "metrics": None,
        "how_to_run": [
            "$env:DEEPSEEK_API_KEY='sk-...'",
            "python scripts/eval/run_layer5_bare.py",
        ],
        "files": ["layer5_bare.json"],
        "note": "未调用生成接口，没有任何准确率数字。",
    }
    common.write_json(run_dir / "layer5_bare.json", payload)
    print(f"[5] 未执行：{reason}（{len(questions)} 题已就绪，配置 Key 后重跑）")
    return {"layer": 5, "status": "not_executed", "reason": reason, "metrics": None, "timings": {}, "files": ["layer5_bare.json"]}


def _metrics(records: list[dict[str, Any]], durations: list[float]) -> dict[str, Any]:
    """只统计真实执行成功的题；报错的题不计入任何分母。"""
    valid = [r for r in records if not r.get("error")]
    n = len(valid)
    answered = [r for r in valid if not r["no_answer"]]
    per_type: dict[str, Any] = {}
    for qtype in ("director", "rating", "rank"):
        group = [r for r in valid if r["type"] == qtype]
        per_type[qtype] = {
            "n": len(group),
            "accuracy": common.ratio(sum(1 for r in group if r["correct"]), len(group)),
        }
    return {
        "n": n,
        "errors": len(records) - n,
        "accuracy": common.ratio(sum(1 for r in valid if r["correct"]), n),
        "answered": len(answered),
        "no_answer_rate": common.ratio(n - len(answered), n),
        "per_type": per_type,
        "latency": common.latency_stats(durations),
    }


def _comparison(layer3: dict[str, Any] | None, layer5: dict[str, Any]) -> dict[str, Any] | None:
    if not layer3 or layer3.get("n") != layer5.get("n"):
        return None
    per_type: dict[str, Any] = {}
    for qtype, group in layer5["per_type"].items():
        base = (layer3.get("per_type") or {}).get(qtype, {})
        per_type[qtype] = {
            "layer3_accuracy": base.get("accuracy"),
            "layer5_accuracy": group.get("accuracy"),
            "delta": (
                round(group["accuracy"] - base["accuracy"], 4)
                if group.get("accuracy") is not None and base.get("accuracy") is not None
                else None
            ),
        }
    return {
        "layer3_accuracy": layer3.get("accuracy"),
        "layer5_accuracy": layer5.get("accuracy"),
        "delta": (
            round(layer5["accuracy"] - layer3["accuracy"], 4)
            if layer5.get("accuracy") is not None and layer3.get("accuracy") is not None
            else None
        ),
        "per_type": per_type,
        "note": "delta = 裸模型 - RAG；正值表示裸模型更好，负值表示 RAG 更好",
    }


def run(
    run_dir: Path,
    engine: Any | None = None,
    compare: dict[str, Any] | None = None,
    limit: int | None = None,
    mock: bool = False,
) -> dict[str, Any]:
    common.setup_console()
    from movie_rag.config import load_settings

    dataset = common.load_dataset(common.DS_FACT)
    questions = dataset["items"][: limit or None]

    if mock:
        question_map = {q["question"]: q for q in questions}
        client = common.ScriptedClient(
            lambda user: common.expected_display(question_map[user]) if user in question_map else "不知道"
        )
    elif engine is not None and engine.settings.has_api_key:
        client = engine.client
    else:
        settings = load_settings()
        if not settings.has_api_key:
            return _not_executed(run_dir, "未检测到 DEEPSEEK_API_KEY", questions)
        from movie_rag.generator import ChatClient

        client = ChatClient(settings)

    if compare is None:
        cached = run_dir / "layer3_fact.json"
        candidates = [cached] if cached.exists() else sorted(common.RESULTS_ROOT.glob("*/layer3_fact.json"), reverse=True)
        for path in candidates:
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if data.get("status") == "executed" and data.get("metrics"):
                compare = data["metrics"]
                if path != cached:
                    print(f"[5] 自动对比最近一次已执行的第 3 层结果：{path.parent.name}/layer3_fact.json")
                break

    started = time.perf_counter()
    print(f"[5] 裸模型对照：{len(questions)} 题，model={client.model}")
    records: list[dict[str, Any]] = []
    durations: list[float] = []
    total = 0.0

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
            answer = client.chat(BARE_SYSTEM, item["question"])
            elapsed_one = time.perf_counter() - t0
            durations.append(elapsed_one)
            total += elapsed_one
            no_answer = (not answer.strip()) or any(marker in answer for marker in NO_ANSWER_MARKERS)
            graded = common.grade_question(item, answer)
            record.update(
                {
                    "answer": answer,
                    "no_answer": no_answer,
                    "correct": graded["correct"] and not no_answer,
                    "partial": graded["partial"],
                    "extractor": graded["detail"].get("rule"),
                }
            )
            if index % 10 == 0 or index == len(questions):
                print(f"[5] 进度 {index}/{len(questions)}")
        except Exception as exc:
            record.update({"error": f"{type(exc).__name__}: {exc}", "correct": False, "no_answer": False})
            records.append(record)
            print(f"[5] 调用失败，停止：{record['error'][:200]}")
            break
        records.append(record)

    metrics = _metrics(records, durations)
    comparison = _comparison(compare, metrics) if compare and not mock else None
    status = "mock_selftest" if mock else ("executed" if not any(r.get("error") for r in records) else "error")

    payload = {
        "layer": 5,
        "title": "裸模型对照",
        "status": status,
        "mode": "bare_model_mock" if mock else "bare_model",
        "mock_only": mock,
        "executed_at": common.now_iso(),
        "config": {
            "questions": len(questions),
            "model": client.model,
            "base_url": client.base_url,
            "data": common.data_fingerprint(),
        },
        "method": {
            "context": "无召回资料、无引用约束，仅 system+question 直接调用",
            "grading": dataset["meta"].get("grading_notes"),
            "comparison": "与第 3 层使用同一批题、同一判分器，只差上下文",
        },
        "metrics": metrics,
        "comparison": comparison,
        "timings": {"retrieval_s": 0.0, "generation_s": round(total, 3), "end_to_end_s": round(time.perf_counter() - started, 3)},
        "errors": [r["error"] for r in records if r.get("error")],
        "files": ["layer5_bare.json", "layer5_bare_details.jsonl"],
    }
    common.write_json(run_dir / "layer5_bare.json", payload)
    common.write_jsonl(run_dir / "layer5_bare_details.jsonl", records)

    err_note = f"，报错 {metrics['errors']} 题（不计入分母）" if metrics["errors"] else ""
    print(f"[5] 裸模型准确率 {_pct(metrics['accuracy'])}（{metrics['n']} 题）{err_note}，耗时 {time.perf_counter() - started:.1f}s")
    if comparison:
        print(
            f"[5] 对比第 3 层：RAG {_pct(comparison['layer3_accuracy'])} → 裸模型 "
            f"{_pct(comparison['layer5_accuracy'])}，delta {comparison['delta']}"
        )

    return {
        "layer": 5,
        "status": status,
        "metrics": metrics,
        "comparison": comparison,
        "timings": payload["timings"],
        "files": payload["files"],
    }


def _pct(value: float | None) -> str:
    return "无样本" if value is None else f"{value * 100:.2f}%"


def main() -> int:
    common.setup_console()
    parser = argparse.ArgumentParser(description="第 5 层：裸模型对照（需要 API Key）")
    parser.add_argument("--out", help="复用已有 run 目录")
    parser.add_argument("--compare", help="第 3 层结果 JSON 路径，用于生成对比")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--mock", action="store_true", help="脚本化假模型自检判分链路（不是真实指标）")
    args = parser.parse_args()

    run_dir = common.create_run_dir(tag="layer5", reuse=args.out)
    compare = None
    if args.compare:
        compare_path = Path(args.compare)
        if not compare_path.exists():
            print(f"[5] --compare 指定的文件不存在：{args.compare}")
            print("[5] 示例：--compare results\\20261108_121544_withkey\\layer3_fact.json")
            print("[5] 不传 --compare 时会自动找最近一次已执行的第 3 层结果")
            return 2
        data = json.loads(compare_path.read_text(encoding="utf-8"))
        compare = data.get("metrics")
    run(run_dir, compare=compare, limit=args.limit, mock=args.mock)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
