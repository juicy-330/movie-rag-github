"""索引构建与持久化：把"电影记录 → 文本块 → 向量 → Faiss 索引"串起来并落盘。

主库产物（artifacts/）与增量库产物（artifacts/incremental/）结构相同但互相独立：
    movies.jsonl   每行 {record, text}；行号即向量行号，是 ID ↔ 电影的唯一映射
    embeddings.npy 文档向量矩阵 (n, dim)，已 L2 归一化
    faiss.index    IndexFlatIP
    manifest.json  模型名、维度、条数、构建时间、查询前缀、dataset_kind 等构建指纹

增量库每次导入后全量重建（几百条秒级完成），不做向量追加：
IndexFlatIP 行号与 movies.jsonl 行号必须严格一一对应，全量重建天然支持新增/更新/删除，
不需要墓碑机制，也不会因追加导致 ID 漂移。
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import numpy as np

from .config import Settings, load_settings
from .data import Movie, build_chunk_text, dataset_stats, load_incremental_movies, load_movies
from .embedder import TextEmbedder
from .vector_store import FaissIndex

MANIFEST_FILE = "manifest.json"
MOVIES_FILE = "movies.jsonl"
EMBEDDINGS_FILE = "embeddings.npy"
FAISS_FILE = "faiss.index"
FORMAT_VERSION = "1.0"


@dataclass
class IndexBundle:
    """一个加载完成的索引：记录、文本块、向量索引与（可选的）编码器。"""

    movies: list[Movie]
    texts: list[str]
    store: FaissIndex
    embedder: TextEmbedder | None
    manifest: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.movies)

    def ensure_embedder(self, settings: Settings) -> TextEmbedder:
        if self.embedder is None:
            self.embedder = TextEmbedder(
                model_name=settings.embed_model,
                query_prefix=settings.query_prefix,
                cache_dir=settings.model_cache_dir,
                local_files_only=settings.local_files_only,
            )
        return self.embedder


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def _read_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def index_exists(artifact_dir: str | Path) -> bool:
    base = Path(artifact_dir)
    return all((base / name).exists() for name in (MANIFEST_FILE, MOVIES_FILE, EMBEDDINGS_FILE, FAISS_FILE))


def build_index(
    settings: Settings | None = None,
    data_path: str | Path | None = None,
    augment_path: str | Path | None = None,
    force: bool = False,
    log: Callable[[str], None] = print,
    dataset_kind: str = "main",
) -> IndexBundle:
    """构建索引并写入产物目录。已存在且非 force 时跳过重建。

    dataset_kind="main" 构建主库（data/movies.json → artifacts/），
    dataset_kind="incremental" 构建增量库（data/movies_incremental.json → artifacts/incremental/）。
    两个库互相独立，主库产物不会因增量导入而变化。
    """
    settings = settings or load_settings()
    if data_path is None:
        data_path = settings.incremental_data_path if dataset_kind == "incremental" else settings.data_path
    settings = replace(settings, data_path=Path(data_path))
    artifact_dir = (
        Path(settings.incremental_artifact_dir) if dataset_kind == "incremental" else Path(settings.artifact_dir)
    )

    if index_exists(artifact_dir) and not force:
        log(f"[skip] 索引已存在：{artifact_dir}（需要重建请加 --force）")
        return load_index(settings, dataset_kind=dataset_kind)

    if dataset_kind == "incremental":
        movies = load_incremental_movies(settings.data_path)
        if not movies:
            raise ValueError(f"增量数据为空：{settings.data_path}")
    else:
        movies = load_movies(settings.data_path, augment_path=augment_path)
        if not movies:
            raise ValueError(f"数据为空：{settings.data_path}")

    texts = [build_chunk_text(m) for m in movies]
    stats = dataset_stats(movies)

    log(f"[1/3] 加载数据 {len(movies)} 条 ← {settings.data_path}（{dataset_kind}）")
    log(f"      字段覆盖：简介 {stats['with_summary']} / 评分 {stats['with_rating']} "
        f"/ 导演 {stats['with_directors']} / 年份 {stats['with_year']} / 类型 {stats['with_genres']}")

    embedder = TextEmbedder(
        model_name=settings.embed_model,
        query_prefix=settings.query_prefix,
        cache_dir=settings.model_cache_dir,
        local_files_only=settings.local_files_only,
    )
    log(f"[2/3] 向量化：{settings.embed_model}（dim={embedder.dim}）")
    embeddings = embedder.encode_documents(texts, show_progress=True)

    store = FaissIndex(dim=embedder.dim)
    store.add(embeddings)
    log(f"[3/3] 建 Faiss 索引：IndexFlatIP，ntotal={store.size}")

    artifact_dir.mkdir(parents=True, exist_ok=True)
    _write_jsonl(
        artifact_dir / MOVIES_FILE,
        [{"record": m.to_record(), "text": t} for m, t in zip(movies, texts)],
    )
    np.save(artifact_dir / EMBEDDINGS_FILE, embeddings)
    store.save(artifact_dir / FAISS_FILE)

    manifest = {
        "format_version": FORMAT_VERSION,
        "built_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "dataset_kind": dataset_kind,
        "data_path": str(Path(settings.data_path).resolve()),
        "data_sha256": hashlib.sha256(Path(settings.data_path).read_bytes()).hexdigest()[:16],
        "rows": len(movies),
        "with_year": stats["with_year"],
        "embed_model": settings.embed_model,
        "embed_dim": embedder.dim,
        "query_prefix": settings.query_prefix,
        "normalized": True,
        "index_type": "IndexFlatIP",
        "stats": stats,
    }
    if dataset_kind == "incremental":
        # 快照口径：增量库的 snapshot_at（由抓取脚本写入）或各条目 fetched_at 最大值，
        # 作为回答与页面标注的快照日期
        manifest["snapshot_at"] = _snapshot_at_from_data(settings.data_path)
        manifest["rank_scope"] = None
    (artifact_dir / MANIFEST_FILE).write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    log(f"[done] 产物写入 {artifact_dir}")

    return IndexBundle(movies=movies, texts=texts, store=store, embedder=embedder, manifest=manifest)


def _snapshot_at_from_data(data_path: str | Path) -> str | None:
    """从增量数据文件读取 snapshot_at（由抓取脚本写入），缺失时取各条目 fetched_at 最大值。"""
    try:
        payload = json.loads(Path(data_path).read_text(encoding="utf-8"))
        rows = payload.get("data") if isinstance(payload, dict) else payload
        if isinstance(payload, dict) and payload.get("snapshot_at"):
            return str(payload["snapshot_at"])
        if isinstance(rows, list):
            stamps = [str(r.get("fetched_at")) for r in rows if isinstance(r, dict) and r.get("fetched_at")]
            return max(stamps) if stamps else None
    except (OSError, json.JSONDecodeError, AttributeError, TypeError):
        pass
    return None


def load_index(settings: Settings | None = None, with_embedder: bool = True, dataset_kind: str = "main") -> IndexBundle:
    """加载已构建的索引；校验模型指纹，不一致直接报错而不是悄悄跑偏。

    dataset_kind="incremental" 加载 artifacts/incremental/ 下的增量索引；
    增量索引缺失时抛 FileNotFoundError，由调用方决定是否降级为主库。
    """
    settings = settings or load_settings()
    artifact_dir = (
        Path(settings.incremental_artifact_dir) if dataset_kind == "incremental" else Path(settings.artifact_dir)
    )
    if not index_exists(artifact_dir):
        raise FileNotFoundError(
            f"未找到索引产物：{artifact_dir}\n先执行：python scripts/build_index.py"
            + ("" if dataset_kind == "main" else " --kind incremental")
        )

    manifest = json.loads((artifact_dir / MANIFEST_FILE).read_text(encoding="utf-8"))
    if manifest.get("embed_model") != settings.embed_model:
        raise ValueError(
            f"索引由 {manifest.get('embed_model')} 构建，当前配置为 {settings.embed_model}；"
            "请改为相同模型或重建索引"
        )

    rows = _read_jsonl(artifact_dir / MOVIES_FILE)
    movies = [Movie.from_record(row["record"]) for row in rows]
    texts = [row.get("text", "") for row in rows]
    embeddings = np.load(artifact_dir / EMBEDDINGS_FILE)
    store = FaissIndex.load(artifact_dir / FAISS_FILE)

    if not (len(movies) == len(texts) == embeddings.shape[0] == store.size):
        raise ValueError(
            f"索引产物不一致：movies={len(movies)}, embeddings={embeddings.shape[0]}, faiss={store.size}"
        )

    embedder = None
    if with_embedder:
        embedder = TextEmbedder(
            model_name=settings.embed_model,
            query_prefix=settings.query_prefix,
            cache_dir=settings.model_cache_dir,
            local_files_only=settings.local_files_only,
        )

    return IndexBundle(movies=movies, texts=texts, store=store, embedder=embedder, manifest=manifest)
