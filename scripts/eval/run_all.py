"""统一评测入口：一次跑完五层，结果写入同一个带时间戳的 run 目录。

用法：
    python scripts/eval/run_all.py --layers 1,2                 # 零成本，现在就能跑
    python scripts/eval/run_all.py                               # 五层全跑（无 Key 时 3/4/5 自动跳过）
    python scripts/eval/run_all.py --layers 3,4,5 --mock          # 无 Key 自检判分链路，数字不可当结论
    python scripts/eval/run_all.py --layers 1,2,3,4,5 --tag full # 自定义目录后缀
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path
from typing import Any

EVAL_DIR = Path(__file__).resolve().parent
if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))

import common  # noqa: E402

REQUIRED_METRICS = ("format_ok_rate", "retry_recovery_rate", "citation_valid_rate", "unsupported_claim_rate")


def ensure_datasets() -> None:
    manifest = common.DATASET_DIR / "datasets_manifest.json"
    current = common.data_fingerprint()["sha256_16"]
    stale = True
    if manifest.exists():
        try:
            stale = json.loads(manifest.read_text(encoding="utf-8")).get("data", {}).get("sha256_16") != current
        except json.JSONDecodeError:
            stale = True
    if stale:
        import make_datasets

        print("[init] 数据集缺失或与当前 movies.json 指纹不一致，重新生成……")
        make_datasets.build_all(verbose=True)


def _engineering_placeholder(reason: str) -> dict[str, Any]:
    return {
        "status": "not_executed",
        "reason": reason,
        "metrics": {key: None for key in REQUIRED_METRICS},
        "note": "没有真实生成样本，四项工程指标全部为 null，不用 0 占位。",
    }


def _print_summary(results: dict[str, dict[str, Any]]) -> None:
    print("\n" + "=" * 78)
    print("评测汇总")
    print("=" * 78)
    for key in sorted(results):
        item = results[key]
        status = item.get("status", "unknown")
        if key == "1" and status == "executed":
            lookup = item["metrics"]["lookup"]
            summary = item["metrics"]["summary"]
            detail = f"lookup Hit@1={_pct(lookup['hit_at_1'])} MRR={lookup['mrr_at_5']}；summary Hit@1={_pct(summary['hit_at_1'])} MRR={summary['mrr_at_5']}"
        elif key == "2" and status == "executed":
            curve = item["metrics"]["curve"]
            last = curve[-1]
            detail = (
                f"0.60 档：fact_hit={_pct(last['true_fact_hit_rate'])} "
                f"summary_hit={_pct(last['true_summary_hit_rate'])} oos_leak={_pct(last['oos_leak_rate'])}；"
                f"类型过滤精确率={_pct(item['metrics']['genre']['micro']['exact_precision'])}"
            )
        elif key == "3" and status == "executed":
            detail = f"准确率={_pct(item['metrics']['accuracy'])}（n={item['metrics']['n']}）"
        elif key == "4" and status == "executed":
            cells = item["metrics"]["cells"]
            detail = f"拒对={cells['拒对']} 拒错={cells['拒错']} 答对={cells['答对']} 答错={cells['答错']}"
        elif key == "5" and status == "executed":
            detail = f"裸模型准确率={_pct(item['metrics']['accuracy'])}"
        elif key == "7" and status == "executed":
            m = item["metrics"]
            detail = (
                f"场景通过={_pct(m['scenario_pass_rate'])} 改写={_pct(m['rewrite_accuracy'])} "
                f"答案={_pct(m['answer_accuracy'])} 引用={_pct(m['citation_accuracy'])}"
            )
        elif status == "mock_selftest":
            detail = "mock 自检（数字仅验证链路，不能作为结论）"
        else:
            detail = item.get("reason", "未执行")
        print(f"  第{key}层  {status:14s}  {detail}")


def _pct(value: float | None) -> str:
    return "无样本" if value is None else f"{value * 100:.2f}%"


def main() -> int:
    common.setup_console()
    parser = argparse.ArgumentParser(description="电影 RAG 五层评测统一入口")
    parser.add_argument("--layers", default="1,2,3,4,5", help="要跑的层，逗号分隔，如 1,2 或 3,4,5")
    parser.add_argument("--mock", action="store_true", help="生成层用脚本化假模型自检（不是真实指标）")
    parser.add_argument("--out", help="复用指定 run 目录")
    parser.add_argument("--tag", default="all", help="run 目录后缀标签")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--limit", type=int, default=None, help="调试用：每层只跑前 N 条")
    args = parser.parse_args()

    layers = [x.strip() for x in args.layers.split(",") if x.strip()]
    unknown = [x for x in layers if x not in {"1", "2", "3", "4", "5", "7"}]
    if unknown:
        print(f"未知的层：{unknown}，可选 1-5 与 7")
        return 2

    ensure_datasets()
    started = time.perf_counter()
    run_dir = common.create_run_dir(tag=args.tag, reuse=args.out)

    from movie_rag.config import load_settings

    settings = load_settings()
    need_engine = bool({"1", "2"} & set(layers)) or (
        settings.has_api_key and bool({"3", "4", "5", "7"} & set(layers))
    ) or (args.mock and bool({"3", "4"} & set(layers)))
    engine = None
    if need_engine:
        from movie_rag.engine import RagEngine

        engine = RagEngine(settings)

    print(f"\n运行目录：{run_dir}")
    print(f"API Key：{'已配置' if settings.has_api_key else '未配置（生成层将显式跳过）'}")
    print(f"计划执行层：{','.join(layers)}{'（mock 模式）' if args.mock else ''}\n")

    import run_layer1_retrieval
    import run_layer2_threshold
    import run_layer3_fact
    import run_layer4_refusal
    import run_layer5_bare
    import run_layer7_multiturn

    results: dict[str, dict[str, Any]] = {}
    timings: dict[str, Any] = {}

    if "1" in layers:
        results["1"] = run_layer1_retrieval.run(run_dir, engine=engine, top_k=args.top_k, limit=args.limit)
        timings["1"] = results["1"].get("timings", {})
    if "2" in layers:
        results["2"] = run_layer2_threshold.run(run_dir, engine=engine, top_k=args.top_k)
        timings["2"] = results["2"].get("timings", {})
    if "3" in layers:
        t0 = time.perf_counter()
        results["3"] = run_layer3_fact.run(run_dir, engine=engine, mock=args.mock, limit=args.limit, top_k=args.top_k)
        results["3"]["layer_wall_s"] = round(time.perf_counter() - t0, 3)
        timings["3"] = results["3"].get("timings", {})
    if "4" in layers:
        t0 = time.perf_counter()
        results["4"] = run_layer4_refusal.run(run_dir, engine=engine, mock=args.mock, limit=args.limit, top_k=args.top_k)
        results["4"]["layer_wall_s"] = round(time.perf_counter() - t0, 3)
        timings["4"] = results["4"].get("timings", {})
    if "5" in layers:
        layer3_metrics = results.get("3", {}).get("metrics") if results.get("3", {}).get("status") == "executed" else None
        t0 = time.perf_counter()
        results["5"] = run_layer5_bare.run(
            run_dir,
            engine=engine,
            compare=layer3_metrics,
            limit=args.limit,
            mock=args.mock,
        )
        results["5"]["layer_wall_s"] = round(time.perf_counter() - t0, 3)
        timings["5"] = results["5"].get("timings", {})
    if "7" in layers:
        t0 = time.perf_counter()
        results["7"] = run_layer7_multiturn.run(run_dir, engine=engine, limit=args.limit)
        results["7"]["layer_wall_s"] = round(time.perf_counter() - t0, 3)
        timings["7"] = results["7"].get("timings", {})

    engineering: dict[str, Any] = {}
    for key in ("3", "4"):
        item = results.get(key, {})
        eng = item.get("engineering_metrics")
        if eng and eng.get("generated", 0) > 0:
            engineering[key] = eng
    if engineering:
        merged = {"status": "executed", "layers": engineering, "metrics": {}}
        for key in REQUIRED_METRICS:
            values = [layer[key] for layer in engineering.values() if layer.get(key) is not None]
            merged["metrics"][key] = round(sum(values) / len(values), 4) if values else None
        merged["sample_size"] = sum(int(layer.get("generated", 0)) for layer in engineering.values())
        merged["note"] = "各层分别计算后按层做等权平均；sample_size 为真实调用过模型的问题总数"
    else:
        merged = _engineering_placeholder("没有真实生成样本（未配置 API Key 或未执行 3/4 层）")
    common.write_json(run_dir / "engineering_metrics_all.json", merged)

    finished = time.perf_counter()
    manifest = {
        "suite": "movie-rag eval",
        "run_id": run_dir.name,
        "started_at": common.now_iso(),
        "wall_s": round(finished - started, 3),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "cwd": str(common.PROJECT_ROOT),
        "mock": args.mock,
        "api_key_present": settings.has_api_key,
        "layers_requested": layers,
        "settings": common.settings_summary(settings),
        "data": common.data_fingerprint(),
        "index": common.index_fingerprint(),
        "timings": timings,
        "layers": results,
        "engineering_metrics": merged,
        "files": sorted(p.name for p in run_dir.iterdir() if p.is_file()),
        "notes": [
            "第 1/2 层不调用模型，数字来自真实检索执行",
            "第 3/4/5 层未配置 Key 时 status=not_executed，metrics=null",
            "mock 模式下的数字只用于验证判分与链路，不能作为模型能力结论",
            "数据集由 scripts/eval/make_datasets.py 从 data/movies.json 确定性生成，数据文件只读",
        ],
    }
    manifest["files"] = sorted({p.name for p in run_dir.iterdir() if p.is_file()} | {"manifest.json"})
    common.write_json(run_dir / "manifest.json", manifest)

    _print_summary(results)
    print(f"\n工程指标：{merged['status']}（sample_size={merged.get('sample_size', 0)}）")
    print(f"总耗时 {finished - started:.1f}s，全部结果在 {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
