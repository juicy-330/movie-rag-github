"""用 Ragas 对导出的真实问答结果做评测（judge = DeepSeek，OpenAI 兼容接口）。

依赖（Python 3.13 下实测组合，装到项目 .venv）
------------------------------------------------
    .\\.venv\\Scripts\\python.exe -m pip install -r scripts\\ragas\\requirements-ragas.txt

环境变量
--------
    DEEPSEEK_API_KEY   必填，judge 与生成同源（也接受 OPENAI_API_KEY 兜底，与项目配置一致）
    MOVIERAG_MODEL     可选，默认 deepseek-chat
    MOVIERAG_BASE_URL  可选，默认 https://api.deepseek.com

用法
----
    # 0) 先看要花多少钱，不调用任何模型
    .\\.venv\\Scripts\\python.exe scripts\\ragas\\run_ragas_eval.py --estimate-only

    # 1) 小样本验证（各类题前 10 条，约 30 题）
    .\\.venv\\Scripts\\python.exe scripts\\ragas\\run_ragas_eval.py --split factual --limit 10

    # 2) 全量事实题（150 条）
    .\\.venv\\Scripts\\python.exe scripts\\ragas\\run_ragas_eval.py --split factual

    # 3) 拒答题：不走 Ragas，走与第 4 层一致的规则判分
    .\\.venv\\Scripts\\python.exe scripts\\ragas\\run_ragas_eval.py --split refusal

    # 4) 只要上下文质量
    .\\.venv\\Scripts\\python.exe scripts\\ragas\\run_ragas_eval.py --metrics context_recall,context_precision

指标取舍（重要）
----------------
这批数据是「短答案事实题 + 资料不足型拒答题」，Ragas 默认指标不能一把梭：

| 指标 | 事实题（150） | 拒答题（75） | 说明 |
|------|--------------|--------------|------|
| faithfulness | 有意义 | 无意义 | 拒答题答案是固定拒答句，没有可核验的断言 |
| response_relevancy | 有意义，但脆弱 | 无意义 | DeepSeek 不保证支持 n>1，Ragas 需要多次采样 |
| context_recall | 有意义 | 无意义 | 该拒题没有实质 reference，"召回全"没有定义 |
| context_precision | 有意义 | 无意义 | 同上 |
| factual_correctness | **实测失效** | 无意义 | 单字段 reference 会被拆成「A is B」再判否，正确答案得 0.0；实测 150 题不可用 |
| answer_correctness | 不推荐 | 无意义 | 中文短答案下 embedding 相似度会系统性抬高分数 |

因此本脚本：
- `--split factual` 才计算 Ragas 指标；
- `--split refusal` 只用规则判分（与第 4 层同一套拒答关键词），并显式说明未计算 Ragas；
- `--split all` 会分别输出两份结果，**不会**合成一个总分。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

RAGAS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = RAGAS_DIR.parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "scripts" / "eval") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "scripts" / "eval"))

RESULTS_ROOT = PROJECT_ROOT / "results"
EXPORT_ROOT = RESULTS_ROOT / "ragas_export"
RUN_ROOT = RESULTS_ROOT / "ragas_runs"

DEFAULT_METRICS = "faithfulness,response_relevancy,context_recall,context_precision"
# factual_correctness 默认不启用：实测在单字段 reference 上结构性失效。
# 例：reference="弗兰克·德拉邦特 Frank Darabont" 会被拆成 "弗兰克·德拉邦特 is Frank Darabont" 再判否，
# 正确答案拿 0.0 分（见 results/ragas_runs 的诊断记录）。字段级正确性改用 _field_check 的确定性判分。

# 每个指标每题大致调用次数（Ragas 0.2 内部实现：分解断言 + 逐条判定，部分批次合并）
CALLS_PER_ITEM = {
    "faithfulness": 2,
    "response_relevancy": 3,   # 需要多次生成再算余弦
    "context_recall": 1,
    "context_precision": 5,    # 每个召回块一次判定，top_k=5
    "factual_correctness": 2,
}
JUDGE_PROMPT_TOKENS = 760  # 由 150 题实测校准：1,256,133 输入 token / 1,650 次调用
JUDGE_OUTPUT_TOKENS = 60   # 由 150 题实测校准：99,585 输出 token / 1,650 次调用


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _latest_export() -> Path:
    if not EXPORT_ROOT.exists():
        raise SystemExit(f"找不到导出目录 {EXPORT_ROOT}，先运行 scripts/ragas/export_ragas_dataset.py")
    dirs = sorted([p for p in EXPORT_ROOT.iterdir() if (p / "ragas_factual.jsonl").exists()])
    if not dirs:
        raise SystemExit("导出目录里没有 ragas_factual.jsonl")
    return dirs[-1]


def _safe_float(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return None if number != number else round(number, 4)  # NaN -> None


def _tok(text: str) -> int:
    """中文为主的粗估：约 1.5 字符 / token。"""
    return max(1, int(len(text or "") / 1.5))


def _payload(metric: str, row: dict[str, Any]) -> str:
    """按指标实际送入 judge 的文本规模估算 token，避免把 5 条上下文重复计 5 次。"""
    question, answer, truth, contexts = row["question"], row["answer"], row["ground_truth"], row["contexts"]
    if metric == "faithfulness":
        return question + answer + "\n".join(contexts)
    if metric == "response_relevancy":
        return question + answer
    if metric == "context_recall":
        return question + answer + "\n".join(contexts) + truth
    if metric == "context_precision":
        return question + (contexts[0] if contexts else "") + truth
    return answer + truth


def _estimate(rows: list[dict[str, Any]], metrics: list[str], price_in: float, price_out: float) -> dict[str, Any]:
    per_metric: dict[str, Any] = {}
    total_in = total_out = 0
    for metric in metrics:
        calls = CALLS_PER_ITEM[metric]
        input_tokens = 0
        for row in rows:
            input_tokens += (_tok(_payload(metric, row)) + JUDGE_PROMPT_TOKENS) * calls
        output_tokens = len(rows) * calls * JUDGE_OUTPUT_TOKENS
        cost = input_tokens / 1_000_000 * price_in + output_tokens / 1_000_000 * price_out
        per_metric[metric] = {
            "calls_per_item": calls,
            "judge_calls": len(rows) * calls,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "cost_cny": round(cost, 3),
        }
        total_in += input_tokens
        total_out += output_tokens
    return {
        "items": len(rows),
        "metrics": per_metric,
        "judge_calls": sum(v["judge_calls"] for v in per_metric.values()),
        "input_tokens": total_in,
        "output_tokens": total_out,
        "cost_cny": round(total_in / 1_000_000 * price_in + total_out / 1_000_000 * price_out, 2),
        "price_cny_per_1m": {"input": price_in, "output": price_out},
        "note": "token 按中文 1.5 字符/token 粗估，未含重试；价格为 DeepSeek 官网缓存未命中价，实际以账单为准。",
    }


# ---------------------------------------------------------------- refusal 判分
def _refusal_scores(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """与第 4 层同一套判分：四格分开，不合并成单一拒答率。"""
    from run_layer4_refusal import REFUSAL_KEYWORDS

    def looks_refused(text: str) -> bool:
        return any(word in (text or "") for word in REFUSAL_KEYWORDS)

    cells = {"拒对": 0, "答错": 0, "拒错": 0, "答对": 0}
    details: list[dict[str, Any]] = []
    for row in rows:
        should_refuse = row["group"] == "should_refuse"
        refused = looks_refused(row["answer"])
        cell = ("拒对" if refused else "答错") if should_refuse else ("拒错" if refused else "答对")
        cells[cell] += 1
        details.append({
            "qid": row["qid"], "type": row["type"], "group": row["group"],
            "question": row["question"], "answer": row["answer"], "cell": cell,
            "needs_user_review": row["needs_user_review"],
        })
    should_refuse_n = sum(1 for r in rows if r["group"] == "should_refuse")
    should_answer_n = len(rows) - should_refuse_n
    return {
        "method": "rule_based_refusal_keywords",
        "note": "沿用第 4 层同一套拒答关键词；这里未计算任何 Ragas 指标（无可核验的 reference）。",
        "cells": cells,
        "rates": {
            "refuse_correct_rate": round(cells["拒对"] / should_refuse_n, 4) if should_refuse_n else None,
            "wrong_answer_on_should_refuse_rate": round(cells["答错"] / should_refuse_n, 4) if should_refuse_n else None,
            "over_refusal_rate": round(cells["拒错"] / should_answer_n, 4) if should_answer_n else None,
            "answer_correct_decision_rate": round(cells["答对"] / should_answer_n, 4) if should_answer_n else None,
        },
        "denominators": {"should_refuse": should_refuse_n, "should_answer": should_answer_n},
        "details": details,
    }


# ---------------------------------------------------------------- 字段级确定性判分
def _field_check(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """格式归一化后的字段级比对，用来区分「系统真错」和「LLM/向量判分误判」。

    只做确定性规则，不调用模型：评分按数值等值（9.7 == 9.70）、排名按整数、
    导演按中英文别名包含（容忍多导演顺序与方括号引用）、类型按标签全包含。
    """
    import re

    def norm(text: str) -> str:
        return re.sub(r"[\s\u3000，。、；：·\-—_（）()《》\[\]“”‘’\"']", "", text or "").lower()

    def numbers(text: str) -> list[float]:
        return [float(x) for x in re.findall(r"\d+(?:\.\d+)?", text or "")]

    def aliases(text: str) -> list[str]:
        parts = [p.strip() for p in re.split(r"[/、]", text or "") if p.strip()]
        out: list[str] = []
        for part in parts:
            out.append(part)
            out.extend(x.strip() for x in re.findall(r"[\u4e00-\u9fff·]+|[A-Za-z][A-Za-z.\- ]*", part) if x.strip())
        return [x for x in out if len(norm(x)) >= 2]

    def judge(row: dict[str, Any]) -> tuple[str, Any, str]:
        qtype, answer, truth = row["type"], row["answer"], row["ground_truth"]
        if qtype == "rating":
            got = numbers(answer)
            expected = float(truth)
            ok = any(abs(v - expected) < 1e-6 for v in got)
            return ("match" if ok else "mismatch"), got, "评分按数值等值比较，容忍 9.7/9.70 与引用编号"
        if qtype == "rank":
            match = re.search(r"第\s*(\d+)\s*(?:名|位)?", answer or "")
            got = [int(match.group(1))] if match else [int(v) for v in numbers(answer)]
            expected = int(re.search(r"\d+", truth).group())
            ok = expected in got
            return ("match" if ok else "mismatch"), got, "排名按「第 N 名」抽取整数比较"
        if qtype == "director":
            got = aliases(answer)
            ok = any(norm(a) in norm(answer) for a in aliases(truth))
            return ("match" if ok else "mismatch"), got, "导演按中英文别名包含匹配，容忍多导演顺序与 NBSP"
        if qtype == "genre":
            expected = [g for g in truth.split("、") if g]
            ok = bool(expected) and all(norm(g) in norm(answer) for g in expected)
            return ("match" if ok else "mismatch"), answer, "类型要求全部标签都出现在答案里"
        return "unsupported_type", None, ""

    details: list[dict[str, Any]] = []
    for row in rows:
        verdict, extracted, note = judge(row)
        details.append({
            "qid": row["qid"], "type": row["type"], "question": row["question"],
            "answer": row["answer"], "ground_truth": row["ground_truth"],
            "extracted": extracted, "verdict": verdict, "rule": note,
        })
    summary = {
        "n": len(details),
        "match": sum(1 for d in details if d["verdict"] == "match"),
        "mismatch": sum(1 for d in details if d["verdict"] == "mismatch"),
        "unsupported_type": sum(1 for d in details if d["verdict"] == "unsupported_type"),
        "mismatch_qids": [d["qid"] for d in details if d["verdict"] == "mismatch"],
        "method": "确定性规则（数值等值 / 排名整数 / 别名包含 / 标签全包含），未调用模型",
    }
    return details, summary


# ---------------------------------------------------------------- Ragas
class _UsageTracker:
    """累计 judge 调用返回的真实 token 用量；拿不到 usage 时单独计数，不估算。"""

    def __init__(self) -> None:
        self.calls = 0
        self.missing_usage_calls = 0
        self.input_tokens = 0
        self.output_tokens = 0

    def handler(self) -> Any:
        from langchain_core.callbacks import BaseCallbackHandler

        tracker = self

        class _Handler(BaseCallbackHandler):
            def on_llm_end(self, response: Any, **kwargs: Any) -> None:
                tracker.calls += 1
                usage = (getattr(response, "llm_output", None) or {}).get("token_usage") or {}
                prompt = usage.get("prompt_tokens") or usage.get("input_tokens")
                completion = usage.get("completion_tokens") or usage.get("output_tokens")
                if prompt is None and getattr(response, "generations", None):
                    meta = getattr(response.generations[0][0].message, "usage_metadata", None) or {}
                    prompt = meta.get("input_tokens")
                    completion = meta.get("output_tokens")
                if prompt is None:
                    tracker.missing_usage_calls += 1
                    return
                tracker.input_tokens += int(prompt)
                tracker.output_tokens += int(completion or 0)

        return _Handler()

    def summary(self, price_in: float, price_out: float) -> dict[str, Any]:
        return {
            "judge_calls_observed": self.calls,
            "calls_without_usage": self.missing_usage_calls,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cost_cny": round(
                self.input_tokens / 1_000_000 * price_in + self.output_tokens / 1_000_000 * price_out, 4
            ),
            "price_cny_per_1m": {"input": price_in, "output": price_out},
            "source": "接口返回的 usage 字段累计；calls_without_usage 表示该次响应未返回 usage。",
        }


def _build_metrics(names: list[str]) -> tuple[list[Any], list[str]]:
    """返回 (metric 实例, ragas 实际列名)。列名必须用 metric.name，不能用 CLI 别名。"""
    from ragas.metrics import (
        FactualCorrectness,
        Faithfulness,
        LLMContextPrecisionWithReference,
        LLMContextRecall,
        ResponseRelevancy,
    )

    registry = {
        "faithfulness": Faithfulness,
        "response_relevancy": ResponseRelevancy,
        "context_recall": LLMContextRecall,
        "context_precision": LLMContextPrecisionWithReference,
        "factual_correctness": FactualCorrectness,
    }
    metrics = [registry[name]() for name in names]
    return metrics, [m.name for m in metrics]


def _run_ragas(rows: list[dict[str, Any]], metrics: list[str], args: argparse.Namespace) -> tuple[Any, list[dict[str, Any]], list[str], dict[str, Any], dict[str, Any], list[str]]:
    import ragas
    from datasets import Dataset
    from langchain_huggingface import HuggingFaceEmbeddings
    from langchain_openai import ChatOpenAI
    from ragas import evaluate
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.run_config import RunConfig

    version = getattr(ragas, "__version__", "unknown")
    if not version.startswith("0.2"):
        raise SystemExit(
            f"当前 ragas={version}，本脚本按 0.2.x API 编写；请 pip install 'ragas>=0.2.14,<0.3'。"
        )

    api_key = os.getenv("DEEPSEEK_API_KEY") or os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise SystemExit("未检测到 DEEPSEEK_API_KEY（或 OPENAI_API_KEY），judge 无法调用。")

    tracker = _UsageTracker()
    judge = LangchainLLMWrapper(ChatOpenAI(
        model=args.judge_model,
        base_url=args.judge_base_url,
        api_key=api_key,
        temperature=0,
        max_retries=3,
        timeout=args.timeout,
        callbacks=[tracker.handler()],
    ))
    embedder = LangchainEmbeddingsWrapper(HuggingFaceEmbeddings(
        model_name=args.embed_model,
        model_kwargs={"device": args.embed_device},
        encode_kwargs={"normalize_embeddings": True},
    ))

    metric_objs, columns = _build_metrics(metrics)

    dataset = Dataset.from_dict({
        "question": [r["question"] for r in rows],
        "answer": [r["answer"] for r in rows],
        "contexts": [r["contexts"] for r in rows],
        "ground_truth": [r["ground_truth"] for r in rows],
    })

    result = evaluate(
        dataset,
        metrics=metric_objs,
        llm=judge,
        embeddings=embedder,
        run_config=RunConfig(max_workers=args.concurrency, timeout=args.timeout),
        raise_exceptions=args.raise_exceptions,
        show_progress=True,
    )

    frame = result.to_pandas()
    if len(frame) != len(rows):
        raise SystemExit(f"Ragas 返回 {len(frame)} 行，输入 {len(rows)} 行，拒绝落盘以免错位。")

    missing = [c for c in columns if c not in frame.columns]
    present = [c for c in columns if c in frame.columns]

    scored: list[dict[str, Any]] = []
    for row, (_, record) in zip(rows, frame.iterrows()):
        item = {
            "qid": row["qid"], "type": row["type"], "group": row["group"],
            "question": row["question"], "ground_truth": row["ground_truth"],
            "needs_user_review": row["needs_user_review"],
        }
        for column in present:
            item[column] = _safe_float(record.get(column))
        for column in missing:
            item[column] = None
        scored.append(item)
    aggregate = {
        str(k): _safe_float(v)
        for k, v in frame[present].mean(numeric_only=True).items()
    } if present else {}
    return result, scored, columns, tracker.summary(args.price_in, args.price_out), aggregate, missing


def _summary(scored: list[dict[str, Any]], columns: list[str]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for metric in columns:
        values = [row[metric] for row in scored if row[metric] is not None]
        summary[metric] = {
            "mean": round(sum(values) / len(values), 4) if values else None,
            "n": len(values),
            "failed": len(scored) - len(values),
        }
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Ragas 评测（judge=DeepSeek）")
    parser.add_argument("--export-dir", default=None, help="导出目录，默认取 results/ragas_export 下最新一次")
    parser.add_argument("--split", choices=["factual", "refusal", "all"], default="factual")
    parser.add_argument("--metrics", default=DEFAULT_METRICS)
    parser.add_argument("--limit", type=int, default=0, help="每个 split 只取前 N 条（小样本验证）")
    parser.add_argument("--judge-model", default=os.getenv("MOVIERAG_MODEL", "deepseek-chat"))
    parser.add_argument("--judge-base-url", default=os.getenv("MOVIERAG_BASE_URL", "https://api.deepseek.com"))
    parser.add_argument("--embed-model", default="BAAI/bge-small-zh-v1.5")
    parser.add_argument("--embed-device", default="cpu")
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--price-in", type=float, default=2.0, help="输入价：元 / 百万 token")
    parser.add_argument("--price-out", type=float, default=3.0, help="输出价：元 / 百万 token")
    parser.add_argument("--estimate-only", action="store_true", help="只估算调用量与费用，不调用模型")
    parser.add_argument("--raise-exceptions", action="store_true", help="调试用：指标失败时直接抛异常")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    export_dir = Path(args.export_dir) if args.export_dir else _latest_export()
    if not export_dir.is_absolute():
        export_dir = PROJECT_ROOT / export_dir
    metrics = [m.strip() for m in args.metrics.split(",") if m.strip()]
    unknown = set(metrics) - set(CALLS_PER_ITEM)
    if unknown:
        raise SystemExit(f"不支持的指标：{sorted(unknown)}")

    splits = ["factual", "refusal"] if args.split == "all" else [args.split]
    data = {
        "factual": _read_jsonl(export_dir / "ragas_factual.jsonl"),
        "refusal": _read_jsonl(export_dir / "ragas_refusal.jsonl"),
    }
    if args.limit:
        data = {k: v[: args.limit] for k, v in data.items()}

    if args.estimate_only:
        target = data["factual"] if args.split != "refusal" else []
        estimate = _estimate(target, metrics, args.price_in, args.price_out)
        print(json.dumps({"export_dir": str(export_dir), "estimate": estimate}, ensure_ascii=False, indent=2))
        if args.split != "factual":
            print("提示：refusal 走规则判分，不产生 judge 调用费用。")
        return 0

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.output) if args.output else RUN_ROOT / f"{stamp}_{args.split}"
    if not out_dir.is_absolute():
        out_dir = PROJECT_ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest: dict[str, Any] = {
        "started_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "export_dir": str(export_dir),
        "split": args.split,
        "limit": args.limit or None,
        "judge_model": args.judge_model,
        "judge_base_url": args.judge_base_url,
        "embed_model": args.embed_model,
        "requested_metrics": metrics,
        "splits": {},
    }

    started = time.perf_counter()
    for split in splits:
        rows = data[split]
        if split == "refusal":
            payload = _refusal_scores(rows)
            (out_dir / "refusal_rule_based.json").write_text(
                json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            manifest["splits"]["refusal"] = {
                "n": len(rows),
                "ragas_metrics": None,
                "reason": "拒答题没有实质 reference，faithfulness/answer_correctness 口径失效；改用规则判分。",
                "file": "refusal_rule_based.json",
            }
            print(f"[refusal] 规则判分：{payload['cells']}（未计算 Ragas）")
            continue

        print(f"[ragas] {split}: {len(rows)} 条，指标={metrics}")
        result, scored, columns, usage, aggregate, missing = _run_ragas(rows, metrics, args)
        summary = _summary(scored, columns)
        with (out_dir / f"{split}_per_item.jsonl").open("w", encoding="utf-8", newline="\n") as handle:
            for item in scored:
                handle.write(json.dumps(item, ensure_ascii=False) + "\n")
        (out_dir / "usage.json").write_text(
            json.dumps(usage, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        field_summary = None
        if split == "factual":
            field_details, field_summary = _field_check(rows)
            with (out_dir / "field_check.jsonl").open("w", encoding="utf-8", newline="\n") as handle:
                for item in field_details:
                    handle.write(json.dumps(item, ensure_ascii=False) + "\n")
            (out_dir / "field_check_summary.json").write_text(
                json.dumps(field_summary, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        (out_dir / f"{split}_summary.json").write_text(json.dumps({
            "split": split,
            "n": len(rows),
            "metrics": summary,
            "ragas_aggregate": aggregate,
            "metrics_without_output": missing,
            "field_check": field_summary,
            "usage": usage,
            "caveats": [
                "contexts 是重跑检索还原的（原明细未落盘上下文），已通过与原始 top1/命中逐题比对。",
                "Ragas 的 response_relevancy 依赖多次采样，DeepSeek 不保证支持 n>1，该项失败率可能偏高。",
                "factual_correctness 在单字段 reference 上实测结构性失效（拆出「A is B」断言后判否，正确答案得 0.0），默认不启用；字段级正确性以 field_check 的确定性判分为准。",
            ],
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        manifest["splits"][split] = {
            "n": len(rows), "metrics": summary, "metric_columns": columns,
            "field_check": field_summary,
            "usage": usage,
            "files": [f"{split}_per_item.jsonl", f"{split}_summary.json", "usage.json"],
        }
        print(f"[ragas] {split} 完成：{ {k: v['mean'] for k, v in summary.items()} }")

    manifest["elapsed_s"] = round(time.perf_counter() - started, 2)
    (out_dir / "run_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[ragas] 输出目录：{out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
