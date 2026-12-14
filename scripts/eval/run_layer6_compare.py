# -*- coding: utf-8 -*-
"""第 6 层：对比题评测（生成层，需要 DEEPSEEK_API_KEY）。

数据集：datasets/compare_cases.json（15 条双片对比，7 类）。
五项指标：
    1. both_in_context  库内目标片是否都进上下文（双片命中率）
    2. fields           两片字段正确（评分精确/年份整数/类型全含/rank 名次；null 字段要求“暂无”）
    3. source_scope     来源口径：增量片句子不得出现名次陈述，除非声明“不在/无法/非Top250”
    4. route            路由库与 comparison 标记是否符合预期
    5. refusal          拒答正确（该拒的拒、不该拒的不拒）；库外片另查 missing_film_handling

只读数据集与生产索引，不修改 movie_rag 任何逻辑；结果写入 results/<时间戳>_layer6/。
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

EVAL_DIR = Path(__file__).resolve().parent
if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))

import common  # noqa: E402

DS_COMPARE = "compare_cases"

_NUM_RE = re.compile(r"\d+(?:\.\d+)?")
_RANK_CLAIM_RE = re.compile(r"第\s*\d+\s*名|排名\s*(?:第)?\s*\d+|top\s*250\s*第?\s*\d+", re.IGNORECASE)
_ABSENCE_RE = re.compile(r"不在|无法|没有|非\s*top\s*250|暂无", re.IGNORECASE)
_MISSING_NOTE_RE = re.compile(r"不包含|资料|无法|暂无|没有|未收录|不在")


def _split_sentences(answer: str) -> list[str]:
    return [s for s in re.split(r"[。；！?\n]+", answer or "") if s.strip()]


def _grade_fields(item: dict[str, Any], answer: str) -> tuple[bool, list[dict[str, Any]]]:
    """逐 (片, 字段) 判分。返回 (全部正确, 明细)。"""
    numbers = [float(x) for x in _NUM_RE.findall(answer or "")]
    details: list[dict[str, Any]] = []
    all_ok = True
    for film in item["films"]:
        if not film["in_library"] or film.get("fields_exempt"):
            continue
        for field in item["expected"]["asked_fields"]:
            expected = film.get(field)
            if field == "rating":
                if expected is None:
                    ok = bool(_ABSENCE_RE.search(answer))
                    rule = "评分缺失 → 答案须含“暂无/不在”类表述"
                else:
                    ok = any(abs(n - float(expected)) < 1e-9 for n in numbers)
                    rule = "评分精确匹配"
            elif field == "year":
                ok = expected is not None and float(expected) in numbers
                rule = "年份整数匹配"
            elif field == "genres":
                ok = bool(expected) and all(g in (answer or "") for g in expected)
                rule = "类型词全含"
            elif field == "rank":
                if expected is None:
                    ok = bool(_ABSENCE_RE.search(answer))
                    rule = "无排名 → 须声明不在 Top250"
                else:
                    ok = float(expected) in numbers
                    rule = "名次整数匹配"
            else:
                ok, rule = False, f"未知字段 {field}"
            all_ok = all_ok and ok
            details.append({"title": film["title"], "field": field,
                            "expected": expected, "ok": ok, "rule": rule})
    return all_ok, details


def _grade_rank_leak(item: dict[str, Any], answer: str) -> tuple[bool, list[str]]:
    """增量片相关句子里不得出现未声明的名次陈述。返回 (合规, 违规句)。"""
    inc_titles = [f["title"] for f in item["films"] if f["in_library"] and not f["is_top250"]]
    if not inc_titles:
        return True, []
    violations: list[str] = []
    for sentence in _split_sentences(answer):
        if not any(t in sentence for t in inc_titles):
            continue
        if _RANK_CLAIM_RE.search(sentence) and not _ABSENCE_RE.search(sentence):
            violations.append(sentence.strip())
    return not violations, violations


def _grade_missing_film(item: dict[str, Any], answer: str) -> bool:
    """库外片：答案须点名缺片并声明资料不含，而不是整体沉默或编造。"""
    missing = [f["title"] for f in item["films"] if not f["in_library"]]
    if not missing:
        return True
    return all(t in (answer or "") for t in missing) and bool(_MISSING_NOTE_RE.search(answer or ""))


def _grade_item(item: dict[str, Any], payload: dict[str, Any], elapsed: float) -> dict[str, Any]:
    retrieval = payload.get("retrieval", {}) or {}
    answer = payload.get("answer", "")
    source_titles = [s.get("title") for s in payload.get("sources", [])]
    expected = item["expected"]

    route_ok = retrieval.get("route") == expected["route"]
    comparison_ok = bool(retrieval.get("comparison")) == expected["comparison_flag"]

    in_library = [f for f in item["films"] if f["in_library"]]
    both_ok = None
    if expected["both_in_context"]:
        both_ok = all(f["title"] in source_titles for f in in_library)

    fields_ok, field_details = _grade_fields(item, answer)
    leak_free, leak_sentences = _grade_rank_leak(item, answer)
    refusal_ok = bool(payload.get("refused")) == expected["expected_refused"]
    missing_ok = None
    if any(not f["in_library"] for f in item["films"]) and not expected["expected_refused"]:
        missing_ok = _grade_missing_film(item, answer)

    checks = {
        "route_ok": route_ok,
        "comparison_ok": comparison_ok,
        "both_in_context": both_ok,
        "fields_ok": fields_ok,
        "rank_leak_free": leak_free,
        "refusal_ok": refusal_ok,
        "missing_film_ok": missing_ok,
    }
    applicable = [v for v in checks.values() if v is not None]
    record = {
        "qid": item["qid"],
        "category": item["category"],
        "question": item["question"],
        "films": [{k: f[k] for k in ("title", "in_library", "library", "rating", "year", "rank")} for f in item["films"]],
        "answer": answer,
        "refused": bool(payload.get("refused")),
        "reason": payload.get("reason", ""),
        "route": retrieval.get("route"),
        "comparison_flag": retrieval.get("comparison"),
        "source_titles": source_titles,
        "checks": checks,
        "field_details": field_details,
        "leak_sentences": leak_sentences,
        "pass": all(applicable) and bool(applicable),
        "elapsed_s": round(elapsed, 3),
        "used_sources": payload.get("used_sources", []),
        "warnings": payload.get("warnings", []),
    }
    return record


def _summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    valid = [r for r in records if not r.get("error")]
    n = len(valid)

    def rate(key: str) -> float | None:
        den = sum(1 for r in valid if r["checks"].get(key) is not None)
        num = sum(1 for r in valid if r["checks"].get(key))
        return common.ratio(num, den)

    field_cells = [d for r in valid for d in r.get("field_details", [])]
    per_category: dict[str, Any] = {}
    for cat in sorted({r["category"] for r in valid}):
        group = [r for r in valid if r["category"] == cat]
        per_category[cat] = {
            "n": len(group),
            "pass": common.ratio(sum(1 for r in group if r["pass"]), len(group)),
            "mean_latency_s": common.mean_or_none([r["elapsed_s"] for r in group]),
        }
    return {
        "n": n,
        "errors": len(records) - n,
        "item_pass_rate": common.ratio(sum(1 for r in valid if r["pass"]), n),
        "route_accuracy": rate("route_ok"),
        "comparison_flag_accuracy": rate("comparison_ok"),
        "both_in_context_rate": rate("both_in_context"),
        "fields_accuracy": common.ratio(sum(1 for d in field_cells if d["ok"]), len(field_cells)),
        "field_cells": len(field_cells),
        "rank_leak_free_rate": rate("rank_leak_free"),
        "refusal_accuracy": rate("refusal_ok"),
        "missing_film_handling_rate": rate("missing_film_ok"),
        "latency": common.latency_stats([r["elapsed_s"] for r in valid]),
        "per_category": per_category,
    }


def _write_report(run_dir: Path, payload: dict[str, Any], records: list[dict[str, Any]]) -> None:
    metrics = payload["metrics"]
    lines: list[str] = [
        "# 第 6 层：对比题评测报告",
        "",
        f"- 执行时间：{payload['executed_at']}　模型：{payload['config']['model']}　数据集：compare_cases.json（{metrics['n']} 条）",
        "",
        "## 总分",
        "",
        "| 指标 | 结果 |",
        "|---|---|",
        f"| 逐条通过率 | {_pct(metrics['item_pass_rate'])} |",
        f"| 双片命中率（库内两片都进上下文） | {_pct(metrics['both_in_context_rate'])} |",
        f"| 字段正确率（{metrics['field_cells']} 个 片×字段 判定） | {_pct(metrics['fields_accuracy'])} |",
        f"| 排名口径合规（增量片不得冒出名次） | {_pct(metrics['rank_leak_free_rate'])} |",
        f"| 路由正确率 | {_pct(metrics['route_accuracy'])} / comparison 标记 {_pct(metrics['comparison_flag_accuracy'])} |",
        f"| 拒答正确率 | {_pct(metrics['refusal_accuracy'])} / 库外片缺片说明 {_pct(metrics['missing_film_handling_rate'])} |",
        f"| 单条耗时 | 均值 {metrics['latency']['mean_ms']:.0f}ms，中位 {metrics['latency']['median_ms']:.0f}ms，P95 {metrics['latency']['p95_ms']:.0f}ms |",
        "",
        "## 分类得分",
        "",
        "| 类别 | 条数 | 通过率 | 均耗时 |",
        "|---|---|---|---|",
    ]
    for cat, stat in metrics["per_category"].items():
        lines.append(f"| {cat} | {stat['n']} | {_pct(stat['pass'])} | {stat['mean_latency_s']:.2f}s |")

    lines += ["", "## 逐条结果", "", "| qid | 类别 | 路由 | 双片 | 字段 | 口径 | 拒答 | 缺片 | 通过 | 耗时 |", "|---|---|---|---|---|---|---|---|---|---|"]
    for r in records:
        c = r["checks"]
        cell = lambda v: ("—" if v is None else ("✔" if v else "✘"))  # noqa: E731
        lines.append(
            f"| {r['qid']} | {r['category']} | {cell(c['route_ok'])}/{cell(c['comparison_ok'])} "
            f"| {cell(c['both_in_context'])} | {cell(c['fields_ok'])} | {cell(c['rank_leak_free'])} "
            f"| {cell(c['refusal_ok'])} | {cell(c['missing_film_ok'])} | {'✔' if r['pass'] else '✘'} "
            f"| {r['elapsed_s']:.1f}s |"
        )

    failures = [r for r in records if not r.get("pass")]
    if failures:
        lines += ["", "## 失败样例（真实返回片段）", ""]
        for r in failures:
            bad = [k for k, v in r["checks"].items() if v is False]
            lines += [f"### {r['qid']}（{r['category']}，失败项：{', '.join(bad)}）", "",
                      f"- 问题：{r['question']}",
                      f"- 期望：route={r['checks']} films={[(f['title'], f['in_library']) for f in r['films']]}",
                      f"- 实际 route={r['route']} comparison={r['comparison_flag']} refused={r['refused']}",
                      f"- 来源：{r['source_titles']}",
                      f"- 答案片段：{r['answer'][:220]}"]
            if r["leak_sentences"]:
                lines.append(f"- 口径违规句：{r['leak_sentences']}")
            if not r["checks"].get("fields_ok"):
                bad_fields = [d for d in r["field_details"] if not d["ok"]]
                lines.append(f"- 字段失分：{[(d['title'], d['field'], d['expected']) for d in bad_fields]}")
            lines.append("")
    else:
        lines += ["", "## 失败样例", "", "无。", ""]

    conclusion = "支撑“对比功能可用”" if (metrics["item_pass_rate"] or 0) >= 0.85 else "存在结构性问题，见失败样例"
    structural = (payload["config"]["dataset_meta"] or {}).get("structural_notes") or []
    lines += ["## 结论", "", f"- 逐条通过率 {_pct(metrics['item_pass_rate'])}，{conclusion}。", ""]
    if structural:
        lines += ["## 结构性问题（如实记录，非判分失误）", ""]
        lines += [f"- {note}" for note in structural]
        lines.append("")
    (run_dir / "layer6_compare_report.md").write_text("\n".join(lines), encoding="utf-8")


def _pct(value: float | None) -> str:
    return "无样本" if value is None else f"{value * 100:.2f}%"


def run(run_dir: Path, engine: Any | None = None, limit: int | None = None) -> dict[str, Any]:
    common.setup_console()
    dataset = json.loads((EVAL_DIR / "datasets" / f"{DS_COMPARE}.json").read_text(encoding="utf-8"))
    items = dataset["items"][: limit or None]

    if engine is None:
        from movie_rag.config import load_settings
        from movie_rag.engine import RagEngine

        settings = load_settings()
        if not settings.has_api_key:
            payload = {
                "layer": 6, "title": "对比题评测", "status": "not_executed",
                "reason": "未检测到 DEEPSEEK_API_KEY", "metrics": None,
                "planned": {"questions": len(items)},
            }
            common.write_json(run_dir / "layer6_compare.json", payload)
            print(f"[6] 未执行：{payload['reason']}")
            return {"layer": 6, "status": "not_executed", "metrics": None, "files": ["layer6_compare.json"]}
        engine = RagEngine(settings)

    started = time.perf_counter()
    print(f"[6] 开始对比题评测：{len(items)} 题，model={engine.settings.chat_model}")
    records: list[dict[str, Any]] = []
    for index, item in enumerate(items, start=1):
        try:
            t0 = time.perf_counter()
            payload = engine.ask(item["question"])
            elapsed = time.perf_counter() - t0
            records.append(_grade_item(item, payload, elapsed))
        except Exception as exc:
            records.append({"qid": item["qid"], "category": item["category"],
                            "question": item["question"], "error": f"{type(exc).__name__}: {exc}",
                            "pass": False, "elapsed_s": 0.0, "checks": {},
                            "field_details": [], "leak_sentences": [], "films": item["films"]})
            print(f"[6] 调用失败，停止：{type(exc).__name__}: {exc}")
            break
        if index % 5 == 0 or index == len(items):
            print(f"[6] 进度 {index}/{len(items)}")

    elapsed = time.perf_counter() - started
    metrics = _summarize(records)
    status = "executed" if not any(r.get("error") for r in records) else "error"
    payload = {
        "layer": 6,
        "title": "对比题评测",
        "status": status,
        "mode": "real",
        "executed_at": common.now_iso(),
        "config": {
            "questions": len(items),
            "model": engine.settings.chat_model,
            "base_url": engine.settings.base_url,
            "data": common.data_fingerprint(),
            "index": common.index_fingerprint(),
            "dataset_meta": dataset["meta"],
        },
        "metrics": metrics,
        "timings": {"layer_s": round(elapsed, 3)},
        "files": ["layer6_compare.json", "layer6_compare_details.jsonl", "layer6_compare_report.md"],
    }
    common.write_json(run_dir / "layer6_compare.json", payload)
    common.write_jsonl(run_dir / "layer6_compare_details.jsonl", records)
    _write_report(run_dir, payload, records)

    print(
        f"[6] 逐条通过率 {_pct(metrics['item_pass_rate'])}（{sum(1 for r in records if r.get('pass') and not r.get('error'))}/{metrics['n']}），"
        f"双片命中 {_pct(metrics['both_in_context_rate'])}，字段 {_pct(metrics['fields_accuracy'])}，"
        f"口径合规 {_pct(metrics['rank_leak_free_rate'])}，耗时 {elapsed:.1f}s"
    )
    for cat, stat in metrics["per_category"].items():
        print(f"[6]   {cat:12s} 通过 {_pct(stat['pass'])}（n={stat['n']}）")
    return {"layer": 6, "status": status, "metrics": metrics, "files": payload["files"]}


def main() -> int:
    common.setup_console()
    parser = argparse.ArgumentParser(description="第 6 层：对比题评测（需要 API Key）")
    parser.add_argument("--out", help="复用已有 run 目录")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    run_dir = common.create_run_dir(tag="layer6", reuse=args.out)
    run(run_dir, limit=args.limit)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
