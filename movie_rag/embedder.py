"""向量层：sentence-transformers 加载 bge-small-zh，文档/查询分别编码。

为什么不直接用 model.encode 的默认批处理？
- 文档侧与查询侧要走同一套归一化，否则 Faiss 内积不等于余弦相似度；
- bge 中文模型官方建议短查询侧加检索指令前缀，文档侧不加，两侧必须区分处理。

离线可用：首次调用会从 HuggingFace 下载权重到缓存目录，之后命中缓存即不再联网；
设置 MOVIERAG_LOCAL_ONLY=1 可强制只读本地缓存（完全离线）。
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Sequence

import numpy as np


class TextEmbedder:
    def __init__(
        self,
        model_name: str,
        query_prefix: str = "",
        cache_dir: str | Path | None = None,
        local_files_only: bool = False,
    ) -> None:
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover - 环境问题
            raise ImportError(
                "缺少 sentence-transformers，请先 pip install -r requirements.txt"
            ) from exc

        self.model_name = model_name
        self.query_prefix = query_prefix
        kwargs: dict = {"device": "cpu"}
        if cache_dir:
            kwargs["cache_folder"] = str(cache_dir)
        if local_files_only:
            kwargs["local_files_only"] = True

        self._model = self._load_model(SentenceTransformer, model_name, kwargs, local_files_only)
        # sentence-transformers 新版把 get_sentence_embedding_dimension 改名为 get_embedding_dimension
        getter = getattr(self._model, "get_embedding_dimension", None) or getattr(
            self._model, "get_sentence_embedding_dimension"
        )
        self.dim: int = int(getter())

    @staticmethod
    def _load_model(cls, model_name: str, kwargs: dict, local_files_only: bool):
        """优先用本地缓存加载，缓存缺失时才联网下载。

        这样第二次启动不会因为 Hub 抖动/被墙而卡在重试队列里，
        真正做到"首次自动下载、之后离线可用"。
        """
        local_kwargs = dict(kwargs, local_files_only=True)
        if local_files_only:
            return cls(model_name, **local_kwargs)
        try:
            return cls(model_name, **local_kwargs)
        except Exception as local_error:  # 缓存缺失或损坏 → 回退到联网下载
            print(f"[embedder] 本地缓存不可用（{type(local_error).__name__}），尝试联网下载 {model_name}")
            return cls(model_name, **kwargs)

    def encode_documents(
        self,
        texts: Sequence[str],
        batch_size: int = 32,
        show_progress: bool = False,
    ) -> np.ndarray:
        """文档侧编码：不加查询前缀，输出 L2 归一化后的 float32 矩阵。"""
        vectors = self._model.encode(
            list(texts),
            batch_size=batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=show_progress,
        )
        return np.asarray(vectors, dtype=np.float32)

    def encode_query(self, query: str) -> np.ndarray:
        """查询侧编码：按需拼接 bge 检索指令前缀，输出单条归一化向量。"""
        text = f"{self.query_prefix}{query}" if self.query_prefix else query
        vector = self._model.encode(
            [text],
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        return np.asarray(vector, dtype=np.float32)[0]

    def encode_queries(self, queries: Sequence[str], batch_size: int = 16) -> np.ndarray:
        texts = [f"{self.query_prefix}{q}" if self.query_prefix else q for q in queries]
        vectors = self._model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        return np.asarray(vectors, dtype=np.float32)
