# -*- coding: utf-8 -*-
"""第 7 层：多轮追问评测（生成层，需要 DEEPSEEK_API_KEY）。

数据集：datasets/multiturn_cases.json（16 个场景 / 30 轮，6 类）。
每个场景是一个独立会话：逐轮把上一轮问答作为 history 传给 engine.ask，
复现 Web 层“会话状态在 web、engine 无状态”的真实调用方式。

逐轮判分（五类）：
    rewrite   指代改写正确：改写后的查询包含应有片名、且不含应排除的旧片名
    answer    答案正确：年份/评分/名次/导演/类型/片名与真实记录一致
    cite      引用正确：本轮 used_sources 对应的片名包含期望片名
    clarify   澄清正确：clarify=True 且未检索（top_k=0）
    refuse    拒答正确：refused=True

指标分母只算声明了对应期望的轮次，未声明的记 null（无样本），不用 0 冒充。
结果写入 results/<时间戳>_layer7/。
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

INC_PATH = common.PROJECT_ROOT / "data" / "movies_incremental.json"
_NUM_RE = re.compile(r"\d+(?:\.\d+)?")


def _library() -> tuple[dict[str, Any], list[str]]:
    """片名 → Movie（主库 + 增量库），以及按片名长度倒序的列表（用于最长匹配）。"""
    pool: dict[str, Any] = {}
    for m in common.load_movies():
        pool.setdefault(m.title, m)
    try:
        from movie_rag.data import load_incremental_movies

        for m in load_incremental_movies(INC_PATH):
            pool.setdefault(m.title, m)
    except (FileNotFoundError, ValueError):
        pass
    titles = sorted(pool, key=len, reverse=True)
    return pool, titles


def _titles_in_text(text: str, titles: list[str]) -> list[str]:
    """按出现顺序返回文本中命中的库内片名（长片名优先，避免子串误判）。"""
    found: list[tuple[int, str]] = []
    masked = text or ""
    for title in titles:
        pos = masked.find(title)
        if pos >= 0:
            found.append((pos, title))
            masked = masked.replace(title, "\u3000" * len(title))
    return [t for _, t in sorted(found)]


def _grade_value(kind: str, value: Any, answer: str) -> tuple[bool, str]:
    if value is None:
        return False, "期望值为 null（数据缺失），该轮不应计分"
    if kind == "year":
        nums = [float(x) for x in _NUM_RE.findall(answer or "")]
        return any(abs(n - float(value)) < 1e-9 for n in nums), "年份整数匹配"
    if kind == "rating":
        graded = common.grade_rating(float(value), answer)
        return bool(graded["correct"]), graded["rule"]
    if kind == "rank":
        graded = common.grade_rank(int(value), answer)
        return bool(graded["correct"]), graded["rule"]
    if kind == "director":
        graded = common.grade_director(list(value), answer)
        return bool(graded["correct"]), graded["rule"]
    if kind == "genres":
        graded = common.grade_genre(list(value), answer)
        return bool(graded["correct"]), graded["rule"]
    return False, f"未知答案类型 {kind}"


def _cite_titles(payload: dict[str, Any]) -> list[str]:
    sources = payload.get("sources") or []
    used = {int(u) for u in (payload.get("used_sources") or [])}
    cited = []
    for i, item in enumerate(sources, start=1):
        if i in used:
            cited.append(str(item.get("title") or ""))
    return cited


def _grade_turn(
    expect: dict[str, Any],
    payload: dict[str, Any],
    previous_answer: str,
    titles: list[str],
    library: dict[str, Any],
) -> tuple[dict[str, bool | None], dict[str, Any]]:
    """返回 (五类判定, 证据)。判定为 None 表示该轮未声明此类期望。"""
    answer = str(payload.get("answer") or "")
    rewritten = (payload.get("retrieval") or {}).get("rewritten_query")
    checks: dict[str, bool | None] = {
        "rewrite": None, "answer": None, "cite": None, "clarify": None, "refuse": None,
    }
    evidence: dict[str, Any] = {
        "rewritten_query": rewritten,
        "cited_titles": _cite_titles(payload),
        "top_k": (payload.get("retrieval") or {}).get("top_k"),
        "clarify": bool(payload.get("clarify")),
        "refused": bool(payload.get("refused")),
    }

    # ---- 指代改写 ----
    if "rewrite_contains" in expect or "rewrite_contains_any" in expect or "rewrite_excludes" in expect:
        text = str(rewritten or "")
        ok = True
        reasons = []
        for title in expect.get("rewrite_contains", []):
            hit = title in text
            ok = ok and hit
            reasons.append(f"需含「{title}」={'是' if hit else '否'}")
        any_list = expect.get("rewrite_contains_any")
        if any_list:
            hit = any(t in text for t in any_list)
            ok = ok and hit
            reasons.append(f"需含其一 {any_list}={'是' if hit else '否'}")
        for title in expect.get("rewrite_excludes", []):
            hit = title in text
            ok = ok and not hit
            reasons.append(f"不得含「{title}」={'是' if not hit else '否'}")
        if not text:
            ok = False
            reasons.append("改写结果为空")
        checks["rewrite"] = ok
        evidence["rewrite_reasons"] = "；".join(reasons)

    # ---- 动态真值：上一轮答案里的第一部库内影片 ----
    derived_title = None
    if expect.get("derive_first_film"):
        mentioned = _titles_in_text(previous_answer, titles)
        derived_title = mentioned[0] if mentioned else None
        evidence["derived_title"] = derived_title
        if derived_title is None:
            checks["rewrite"] = False
            checks["answer"] = False
            evidence["derive_error"] = "上一轮答案里没有可识别的库内片名，无法确定“第一部”"
            return checks, evidence
        movie = library[derived_title]
        text = str(rewritten or "")
        checks["rewrite"] = derived_title in text
        evidence["rewrite_reasons"] = f"需含「{derived_title}」={'是' if checks['rewrite'] else '否'}"
        if expect["derive_first_film"] == "year":
            ok, rule = _grade_value("year", movie.year, answer)
        elif expect["derive_first_film"] == "genres":
            ok, rule = _grade_value("genres", list(movie.genres), answer)
        else:
            ok, rule = derived_title in answer, "片名包含匹配"
        checks["answer"] = ok
        evidence["answer_rule"] = rule
        checks["cite"] = any(t == derived_title for t in evidence["cited_titles"])

    # ---- 答案 ----
    if "answer_value" in expect:
        ok, rule = _grade_value(expect["answer_value"]["kind"], expect["answer_value"]["value"], answer)
        checks["answer"] = bool(ok)
        evidence["answer_rule"] = rule
    if "answer_contains_titles" in expect:
        ok = all(t in answer for t in expect["answer_contains_titles"])
        checks["answer"] = bool(checks["answer"] is not False and ok) if checks["answer"] is not None else ok
        evidence.setdefault("answer_rule", "片名全部包含匹配")
    if "answer_contains_any" in expect:
        ok = any(t in answer for t in expect["answer_contains_any"])
        checks["answer"] = bool(checks["answer"] is not False and ok) if checks["answer"] is not None else ok
        evidence.setdefault("answer_rule", "片名任一包含匹配")

    # ---- 引用 ----
    if "cite_titles" in expect:
        checks["cite"] = all(t in evidence["cited_titles"] for t in expect["cite_titles"])
    if "cite_titles_any" in expect:
        hit = any(t in evidence["cited_titles"] for t in expect["cite_titles_any"])
        checks["cite"] = hit if checks["cite"] is None else bool(checks["cite"] and hit)

    # ---- 澄清 / 拒答 ----
    if expect.get("must_clarify"):
        checks["clarify"] = bool(payload.get("clarify")) and int(evidence["top_k"] or 0) == 0
    if expect.get("must_refuse"):
        checks["refuse"] = bool(payload.get("refused"))
    return checks, evidence


def run(run_dir: Path, engine: Any | None = None, limit: int | None = None) -> dict[str, Any]:
    common.setup_console()
    dataset = json.loads((EVAL_DIR / "datasets" / "multiturn_cases.json").read_text(encoding="utf-8"))
    scenarios = dataset["items"][: limit or None]
    library, titles = _library()

    if engine is None:
        from movie_rag.config import load_settings
        from movie_rag.engine import RagEngine

        settings = load_settings()
        if not settings.has_api_key:
            payload = {
                "layer": 7, "title": "多轮追问评测", "status": "not_executed",
                "reason": "未检测到 DEEPSEEK_API_KEY",
                "planned": {"scenarios": len(scenarios),
                            "turns": sum(len(s["turns"]) for s in scenarios)},
                "metrics": None,
            }
            common.write_json(run_dir / "layer7_multiturn.json", payload)
            print(f"[7] 未执行：{payload['reason']}")
            return {"layer": 7, "status": "not_executed", "metrics": None, "files": ["layer7_multiturn.json"]}
        engine = RagEngine(settings)

    started = time.perf_counter()
    print(f"[7] 开始多轮追问评测：{len(scenarios)} 个会话，"
          f"{sum(len(s['turns']) for s in scenarios)} 轮，model={engine.settings.chat_model}")

    records: list[dict[str, Any]] = []
    for s_index, scenario in enumerate(scenarios, start=1):
        history: list[dict[str, Any]] = []
        previous_answer = ""
        scenario_ok = True
        for t_index, turn in enumerate(scenario["turns"], start=1):
            record: dict[str, Any] = {
                "qid": scenario["qid"],
                "category": scenario["category"],
                "turn": t_index,
                "turns_total": len(scenario["turns"]),
                "question": turn["question"],
                "expect": turn.get("expect", {}),
            }
            try:
                t0 = time.perf_counter()
                payload = engine.ask(turn["question"], history=history or None)
                elapsed = time.perf_counter() - t0
                checks, evidence = _grade_turn(
                    turn.get("expect", {}), payload, previous_answer, titles, library
                )
                judged = [v for v in checks.values() if v is not None]
                record.update(
                    {
                        "answer": payload.get("answer", ""),
                        "checks": checks,
                        "evidence": evidence,
                        # 没有声明任何期望的轮次（如“推荐几部科幻电影”）
                        # 只作为后续轮的上下文，不参与判分，记为通过并标注 unjudged
                        "unjudged": not judged,
                        "passed": all(judged) if judged else True,
                        "elapsed_s": round(elapsed, 3),
                        "route": (payload.get("retrieval") or {}).get("route"),
                        "warnings": payload.get("warnings", []),
                    }
                )
                history.append({"q": turn["question"], "a": str(payload.get("answer") or "")})
                previous_answer = str(payload.get("answer") or "")
            except Exception as exc:
                record.update({
                    "error": f"{type(exc).__name__}: {exc}",
                    "passed": False, "checks": {}, "evidence": {},
                    "elapsed_s": 0.0, "answer": "",
                })
                scenario_ok = False
                records.append(record)
                print(f"[7] 调用失败：{record['error'][:200]}")
                break
            scenario_ok = scenario_ok and bool(record["passed"])
            records.append(record)
        if s_index % 4 == 0 or s_index == len(scenarios):
            print(f"[7] 进度 {s_index}/{len(scenarios)} 个会话")

    elapsed = time.perf_counter() - started
    metrics = _summarize(records)
    status = "executed" if not any(r.get("error") for r in records) else "error"
    payload = {
        "layer": 7,
        "title": "多轮追问评测",
        "status": status,
        "mode": "real",
        "executed_at": common.now_iso(),
        "config": {
            "scenarios": len(scenarios),
            "turns": len(records),
            "model": engine.settings.chat_model,
            "data": common.data_fingerprint(),
            "index": common.index_fingerprint(),
            "dataset_meta": dataset["meta"],
        },
        "metrics": metrics,
        "timings": {"layer_s": round(elapsed, 3)},
        "errors": [r["error"] for r in records if r.get("error")],
        "files": ["layer7_multiturn.json", "layer7_multiturn_details.jsonl", "layer7_multiturn_report.md"],
    }
    common.write_json(run_dir / "layer7_multiturn.json", payload)
    common.write_jsonl(run_dir / "layer7_multiturn_details.jsonl", records)
    _write_report(run_dir, payload, records)

    print(
        f"[7] 场景通过 {_pct(metrics['scenario_pass_rate'])}，改写 {_pct(metrics['rewrite_accuracy'])}，"
        f"答案 {_pct(metrics['answer_accuracy'])}，引用 {_pct(metrics['citation_accuracy'])}，"
        f"澄清/拒答 {_pct(metrics['clarify_refusal_accuracy'])}，耗时 {elapsed:.1f}s"
    )
    return {"layer": 7, "status": status, "metrics": metrics,
            "timings": payload["timings"], "files": payload["files"]}


def _summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    valid = [r for r in records if not r.get("error")]

    def rate(key: str) -> float | None:
        judged = [r for r in valid if (r.get("checks") or {}).get(key) is not None]
        return common.ratio(sum(1 for r in judged if r["checks"][key]), len(judged))

    def group_rate(key: str) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for cat in sorted({r["category"] for r in valid}):
            group = [r for r in valid if r["category"] == cat]
            judged = [r for r in group if (r.get("checks") or {}).get(key) is not None]
            out[cat] = {
                "n": len(group),
                "judged": len(judged),
                "correct": sum(1 for r in judged if r["checks"][key]),
                "rate": common.ratio(sum(1 for r in judged if r["checks"][key]), len(judged)),
            }
        return out

    scenarios: dict[str, list[dict[str, Any]]] = {}
    for r in records:
        scenarios.setdefault(r["qid"], []).append(r)
    scenario_pass = sum(1 for rows in scenarios.values() if all(x.get("passed") for x in rows))

    clarify_turns = [r for r in valid if (r.get("checks") or {}).get("clarify") is not None]
    refuse_turns = [r for r in valid if (r.get("checks") or {}).get("refuse") is not None]
    cr_judged = clarify_turns + refuse_turns
    cr_correct = sum(1 for r in clarify_turns if r["checks"]["clarify"]) + \
        sum(1 for r in refuse_turns if r["checks"]["refuse"])

    return {
        "n_scenarios": len(scenarios),
        "n_turns": len(valid),
        "errors": len(records) - len(valid),
        "scenario_pass_rate": common.ratio(scenario_pass, len(scenarios)),
        "turn_pass_rate": common.ratio(sum(1 for r in valid if r.get("passed")), len(valid)),
        "rewrite_accuracy": rate("rewrite"),
        "answer_accuracy": rate("answer"),
        "citation_accuracy": rate("cite"),
        "clarify_refusal_accuracy": common.ratio(cr_correct, len(cr_judged)),
        "clarify_accuracy": common.ratio(
            sum(1 for r in clarify_turns if r["checks"]["clarify"]), len(clarify_turns)),
        "refusal_accuracy": common.ratio(
            sum(1 for r in refuse_turns if r["checks"]["refuse"]), len(refuse_turns)),
        "denominators": {
            "rewrite": sum(1 for r in valid if (r.get("checks") or {}).get("rewrite") is not None),
            "answer": sum(1 for r in valid if (r.get("checks") or {}).get("answer") is not None),
            "cite": sum(1 for r in valid if (r.get("checks") or {}).get("cite") is not None),
            "clarify": len(clarify_turns),
            "refuse": len(refuse_turns),
        },
        "by_category": {
            cat: {
                "turns": len([r for r in valid if r["category"] == cat]),
                "turn_pass_rate": common.ratio(
                    sum(1 for r in valid if r["category"] == cat and r.get("passed")),
                    len([r for r in valid if r["category"] == cat])),
                "rewrite": group_rate("rewrite").get(cat),
                "answer": group_rate("answer").get(cat),
                "cite": group_rate("cite").get(cat),
            }
            for cat in sorted({r["category"] for r in valid})
        },
        "latency": common.latency_stats([r["elapsed_s"] for r in valid]),
    }


def _write_report(run_dir: Path, payload: dict[str, Any], records: list[dict[str, Any]]) -> None:
    m = payload["metrics"]
    lines = [
        "# 第 7 层：多轮追问评测报告",
        "",
        f"- 执行时间：{payload['executed_at']}　模型：{payload['config']['model']}",
        f"- 规模：{m['n_scenarios']} 个会话 / {m['n_turns']} 轮",
        "",
        "## 总分",
        "",
        "| 指标 | 结果 |",
        "|---|---|",
        f"| 场景全通过率 | {_pct(m['scenario_pass_rate'])} |",
        f"| 单轮通过率 | {_pct(m['turn_pass_rate'])} |",
        f"| 指代改写正确率 | {_pct(m['rewrite_accuracy'])}（n={m['denominators']['rewrite']}） |",
        f"| 答案正确率 | {_pct(m['answer_accuracy'])}（n={m['denominators']['answer']}） |",
        f"| 引用影片正确率 | {_pct(m['citation_accuracy'])}（n={m['denominators']['cite']}） |",
        f"| 澄清/拒答正确率 | {_pct(m['clarify_refusal_accuracy'])}"
        f"（澄清 n={m['denominators']['clarify']}，拒答 n={m['denominators']['refuse']}） |",
        f"| 单轮耗时 | 均值 {m['latency']['mean_ms']:.0f}ms，中位 {m['latency']['median_ms']:.0f}ms，"
        f"P95 {m['latency']['p95_ms']:.0f}ms |",
        "",
        "## 分类",
        "",
        "| 类别 | 轮数 | 单轮通过率 | 改写 | 答案 | 引用 |",
        "|---|---|---|---|---|---|",
    ]
    for cat, stat in m["by_category"].items():
        def cell(key: str) -> str:
            value = (stat.get(key) or {}).get("rate")
            return "—" if value is None else f"{value * 100:.2f}%"
        lines.append(f"| {cat} | {stat['turns']} | {_pct(stat['turn_pass_rate'])} "
                     f"| {cell('rewrite')} | {cell('answer')} | {cell('cite')} |")

    lines += ["", "## 逐条结果", "",
              "| qid | 轮 | 类别 | 改写 | 答案 | 引用 | 澄清 | 拒答 | 通过 | 耗时 |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for r in records:
        c = r.get("checks") or {}
        cb = lambda v: "—" if v is None else ("✔" if v else "✘")  # noqa: E731
        lines.append(
            f"| {r['qid']} | {r['turn']}/{r.get('turns_total', '-')} | {r['category']} "
            f"| {cb(c.get('rewrite'))} | {cb(c.get('answer'))} | {cb(c.get('cite'))} "
            f"| {cb(c.get('clarify'))} | {cb(c.get('refuse'))} | {'✔' if r.get('passed') else '✘'} "
            f"| {r.get('elapsed_s', 0):.1f}s |"
        )

    failures = [r for r in records if not r.get("passed")]
    lines += ["", "## 失败轮次（真实返回片段）", ""]
    if not failures:
        lines.append("无。")
    for r in failures:
        bad = [k for k, v in (r.get("checks") or {}).items() if v is False]
        lines += [
            f"### {r['qid']} 第 {r['turn']} 轮（失败项：{', '.join(bad) or r.get('error', '执行失败')}）",
            "",
            f"- 问题：{r['question']}",
            f"- 改写：{(r.get('evidence') or {}).get('rewritten_query')}",
            f"- 引用：{(r.get('evidence') or {}).get('cited_titles')}",
            f"- 澄清={((r.get('evidence') or {}).get('clarify'))} 拒答={((r.get('evidence') or {}).get('refused'))}",
            f"- 答案：{(r.get('answer') or '')[:220]}",
            "",
        ]
    (run_dir / "layer7_multiturn_report.md").write_text("\n".join(lines), encoding="utf-8")


def _pct(value: float | None) -> str:
    return "无样本" if value is None else f"{value * 100:.2f}%"


def main() -> int:
    common.setup_console()
    parser = argparse.ArgumentParser(description="第 7 层：多轮追问评测（需要 API Key）")
    parser.add_argument("--out", help="复用已有 run 目录")
    parser.add_argument("--limit", type=int, default=None, help="只跑前 N 个会话")
    args = parser.parse_args()
    run_dir = common.create_run_dir(tag="layer7", reuse=args.out)
    run(run_dir, limit=args.limit)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
