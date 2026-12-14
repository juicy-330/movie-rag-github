"""评测套件公共设施：数据集读取、run 目录、落盘、计时、判分。

隔离原则：本目录只读取 data/movies.json 与 artifacts/，不修改 movie_rag 下任何
检索/生成逻辑；所有产物写到 results/<时间戳>_<tag>/，已存在时追加序号，绝不覆盖历史。
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Sequence

EVAL_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EVAL_DIR.parents[1]
DATASET_DIR = EVAL_DIR / "datasets"
RESULTS_ROOT = PROJECT_ROOT / "results"
DATA_PATH = PROJECT_ROOT / "data" / "movies.json"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# 数据集文件名（不含扩展名）
DS_LOOKUP = "retrieval_lookup"
DS_SUMMARY = "retrieval_summary"
DS_OOS = "oos_questions"
DS_FACT = "fact_questions"
DS_REFUSAL = "refusal_questions"
DS_GENRE = "genre_filter_cases"

DATASET_NAMES = (DS_LOOKUP, DS_SUMMARY, DS_OOS, DS_FACT, DS_REFUSAL, DS_GENRE)


def setup_console() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def data_fingerprint() -> dict[str, Any]:
    raw = DATA_PATH.read_bytes()
    return {
        "path": str(DATA_PATH.relative_to(PROJECT_ROOT)),
        "sha256_16": hashlib.sha256(raw).hexdigest()[:16],
        "bytes": len(raw),
    }


def index_fingerprint() -> dict[str, Any]:
    manifest = PROJECT_ROOT / "artifacts" / "manifest.json"
    if not manifest.exists():
        return {}
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    keep = ("built_at", "rows", "embed_model", "embed_dim", "query_prefix", "index_type", "data_sha256", "stats")
    return {k: payload.get(k) for k in keep}


def settings_summary(settings: Any) -> dict[str, Any]:
    return {
        "embed_model": settings.embed_model,
        "query_prefix": settings.query_prefix,
        "top_k": settings.top_k,
        "chat_model": settings.chat_model,
        "base_url": settings.base_url,
        "api_key_present": settings.has_api_key,
    }


def load_movies() -> list[Any]:
    """用主链路同一个 loader 读数据，保证评测 ground truth 与索引记录字段一致。"""
    from movie_rag.data import load_movies as _load

    return _load(DATA_PATH)


def create_run_dir(tag: str | None = None, reuse: str | None = None) -> Path:
    if reuse:
        path = Path(reuse)
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        path.mkdir(parents=True, exist_ok=True)
        return path
    RESULTS_ROOT.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base = f"{stamp}_{tag}" if tag else stamp
    path = RESULTS_ROOT / base
    seq = 1
    while path.exists():
        path = RESULTS_ROOT / f"{base}_{seq:02d}"
        seq += 1
    path.mkdir(parents=True)
    return path


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_csv(path: Path, rows: Sequence[dict[str, Any]], columns: Sequence[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(columns or (rows[0].keys() if rows else []))
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _generate_datasets() -> None:
    import make_datasets  # 同目录，懒加载避免循环导入

    make_datasets.build_all(verbose=False)


def load_dataset(name: str, auto_generate: bool = True) -> dict[str, Any]:
    path = DATASET_DIR / f"{name}.json"
    if not path.exists():
        if not auto_generate:
            raise FileNotFoundError(f"缺少数据集 {path}，先运行 python scripts/eval/make_datasets.py")
        _generate_datasets()
    return json.loads(path.read_text(encoding="utf-8"))


def latency_stats(values: Sequence[float]) -> dict[str, Any]:
    """输入秒列表，输出毫秒统计；无样本时返回 count=0。"""
    if not values:
        return {"count": 0, "mean_ms": None, "median_ms": None, "p95_ms": None, "max_ms": None}
    ms = sorted(v * 1000 for v in values)
    idx = min(len(ms) - 1, int(round(0.95 * (len(ms) - 1))))
    return {
        "count": len(ms),
        "mean_ms": round(statistics.fmean(ms), 2),
        "median_ms": round(statistics.median(ms), 2),
        "p95_ms": round(ms[idx], 2),
        "max_ms": round(ms[-1], 2),
    }


def ratio(num: int | float, den: int | float) -> float | None:
    """分母为 0 时返回 None（JSON null），显式表示“无样本”，不用 0 冒充。"""
    if not den:
        return None
    return round(float(num) / float(den), 4)


def mean_or_none(values: Sequence[float]) -> float | None:
    if not values:
        return None
    return round(statistics.fmean(values), 4)


# ---------------- 判分 ----------------

_NUM_RE = re.compile(r"\d+(?:\.\d+)?")
_RANK_PATTERNS = (
    re.compile(r"第\s*(\d+)\s*名"),
    re.compile(r"排名\s*(?:第)?\s*(\d+)"),
    re.compile(r"top\s*(\d+)", re.IGNORECASE),
    re.compile(r"(\d+)\s*/\s*250"),
)
_NAME_PUNCT_RE = re.compile(r"[\s·・.,'\"()（）\-—_/]+")
# 用 CJK 字符区判断“中文段”，不能用 isascii()：Yôjirô / Vallée / Kôyama
# 这类带重音符号的拉丁字母 isascii() 为 False，会被误判成中文。
_CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")


def normalize_name(text: str) -> str:
    return _NAME_PUNCT_RE.sub("", text or "").lower()


def _is_cjk_token(token: str) -> bool:
    return bool(_CJK_RE.search(token))


def person_aliases(name: str) -> list[str]:
    """'宫崎骏 Hayao Miyazaki' → 全名 / 中文段 / 英文段，三种都算命中。"""
    raw = (name or "").strip()
    if not raw:
        return []
    aliases = {raw}
    tokens = raw.split()
    chinese = [t for t in tokens if _is_cjk_token(t)]
    english = [t for t in tokens if not _is_cjk_token(t)]
    if chinese:
        aliases.add(" ".join(chinese))
    if english:
        aliases.add(" ".join(english))
    return [a for a in aliases if a]


def grade_rating(expected: float, answer: str) -> dict[str, Any]:
    numbers = [float(x) for x in _NUM_RE.findall(answer or "")]
    return {
        "correct": any(abs(n - float(expected)) < 1e-9 for n in numbers),
        "extracted": numbers[:12],
        "rule": "数字精确匹配（多个数字中任一命中即算对）",
    }


def grade_rank(expected: int, answer: str) -> dict[str, Any]:
    found: list[int] = []
    for pattern in _RANK_PATTERNS:
        found.extend(int(x) for x in pattern.findall(answer or ""))
    return {
        "correct": int(expected) in found,
        "extracted": found[:12],
        "rule": "“第N名 / 排名N / TopN / N/250”中提取整数并与真实排名精确匹配",
    }


def grade_director(expected: Sequence[str], answer: str) -> dict[str, Any]:
    normalized_answer = normalize_name(answer)
    hits: list[bool] = []
    for name in expected:
        aliases = [normalize_name(a) for a in person_aliases(name)]
        hits.append(any(alias and alias in normalized_answer for alias in aliases))
    return {
        "correct": bool(hits) and all(hits),
        "partial": round(sum(hits) / len(hits), 4) if hits else 0.0,
        "per_director": hits,
        "rule": "中英文任一别名包含匹配；多导演需全部命中",
    }


def grade_genre(expected: Sequence[str], answer: str) -> dict[str, Any]:
    hits = [g in (answer or "") for g in expected]
    return {
        "correct": bool(hits) and all(hits),
        "partial": round(sum(hits) / len(hits), 4) if hits else 0.0,
        "per_genre": hits,
        "rule": "剧中类型词全部出现在答案中（包含匹配）",
    }


def grade_question(item: dict[str, Any], answer: str) -> dict[str, Any]:
    """按题目类型分派判分；返回 {correct, partial, detail}。"""
    qtype = item.get("type", "")
    expected = item.get("expected", {})
    value = expected.get("value")
    if qtype == "rating":
        result = grade_rating(float(value), answer)
    elif qtype == "rank":
        result = grade_rank(int(value), answer)
    elif qtype == "director":
        result = grade_director(list(value), answer)
    elif qtype == "genre":
        result = grade_genre(list(value), answer)
    else:
        raise ValueError(f"未知题型：{qtype}")
    return {
        "correct": bool(result["correct"]),
        "partial": float(result.get("partial", 1.0 if result["correct"] else 0.0)),
        "detail": result,
    }


def expected_display(item: dict[str, Any]) -> str:
    expected = item.get("expected", {})
    display = expected.get("display")
    if display:
        return str(display)
    value = expected.get("value")
    if isinstance(value, list):
        return "、".join(str(v) for v in value)
    return str(value)


def compact_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """把 engine.ask 的完整返回裁剪成落盘友好的记录，保留指标所需字段。"""
    retrieval = payload.get("retrieval", {}) or {}
    return {
        "answer": payload.get("answer", ""),
        "refused": bool(payload.get("refused")),
        "reason": payload.get("reason", ""),
        "generated": bool(payload.get("generated")),
        "used_sources": payload.get("used_sources", []),
        "format_ok": bool(payload.get("format_ok")),
        "format_source": payload.get("format_source", ""),
        "structured": bool(payload.get("structured")),
        "attempts": int(payload.get("attempts", 0) or 0),
        "citation_valid": bool(payload.get("citation_valid", True)),
        "uncited_claims": payload.get("uncited_claims", []),
        "source_titles": [s.get("title") for s in payload.get("sources", [])],
        "top1_similarity": (retrieval.get("hits") or [{}])[0].get("similarity") if retrieval.get("hits") else None,
        "warnings": payload.get("warnings", []),
    }


class ScriptedClient:
    """mock 用的脚本化“模型”，只验证判分与链路，不代表任何真实模型能力。"""

    base_url = "mock://local"
    model = "mock-scripted"

    def __init__(self, policy) -> None:
        self.policy = policy
        self.warnings: list[str] = []
        self.last_mode = "structured"
        self.calls = 0

    def complete(self, messages, **kwargs) -> str:  # noqa: ANN001
        self.calls += 1
        user = messages[-1]["content"] if messages else ""
        return json.dumps(self.policy(user), ensure_ascii=False)

    def chat(self, system: str, user: str) -> str:  # noqa: ANN001
        self.calls += 1
        output = self.policy(user)
        if isinstance(output, str):
            return output
        return json.dumps(output, ensure_ascii=False)


def question_from_messages(text: str) -> str:
    match = re.search(r"【问题】(.*?)(?:\n|$)", text or "")
    return match.group(1).strip() if match else ""
