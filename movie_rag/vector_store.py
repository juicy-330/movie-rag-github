"""索引层：Faiss IndexFlatIP + 向量归一化 = 精确余弦检索。

选 IndexFlatIP 而不是 IVF/HNSW 的理由：
- 语料只有 250 条，暴力检索是精确解，召回率 100%，毫秒级完成；
- 无训练过程、无超参，索引文件可直接落盘复用，同类目规模下最稳；
- 需要"先按元数据过滤再语义检索"时，精确检索能保证过滤后的 top-k 依然准确
  （近似索引在过滤场景下会有漏召回）。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


class FaissIndex:
    def __init__(self, dim: int) -> None:
        import faiss  # 延迟导入，便于无 faiss 环境下只做数据层操作

        self.dim = int(dim)
        self._index = faiss.IndexFlatIP(self.dim)
        self._faiss = faiss

    @property
    def size(self) -> int:
        return int(self._index.ntotal)

    def add(self, vectors: np.ndarray) -> None:
        if vectors.ndim != 2 or vectors.shape[1] != self.dim:
            raise ValueError(f"向量维度不匹配：期望 (n,{self.dim})，实际 {vectors.shape}")
        if self.size and self.size != vectors.shape[0]:
            raise ValueError(
                f"索引中已有 {self.size} 条向量，新增 {vectors.shape[0]} 条会导致 ID 错位"
            )
        self._index.add(np.ascontiguousarray(vectors, dtype=np.float32))

    def search(self, query_vector: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        """返回 (余弦相似度分数, 行号)，均已按分数降序。"""
        if self.size == 0:
            return np.empty(0, dtype=np.float32), np.empty(0, dtype=np.int64)
        k = max(1, min(int(k), self.size))
        q = np.ascontiguousarray(query_vector.reshape(1, -1), dtype=np.float32)
        scores, positions = self._index.search(q, k)
        return scores[0], positions[0]

    def vector(self, position: int) -> np.ndarray:
        """取回第 position 条已入索引的向量（相似影片推荐用，避免重复编码）。"""
        if not 0 <= int(position) < self.size:
            raise IndexError(f"行号越界：{position}（索引共 {self.size} 条）")
        out = np.empty(self.dim, dtype=np.float32)
        self._index.reconstruct(int(position), out)
        return out

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        # 用序列化字节写盘：faiss 的 C++ 文件接口按窄字符打开路径，
        # Windows 下遇到中文目录会直接失败，所以不走 write_index(str(path))。
        path.write_bytes(self._faiss.serialize_index(self._index).tobytes())

    @classmethod
    def load(cls, path: str | Path) -> "FaissIndex":
        import faiss

        # 同上：read_index 打不开中文路径，改为读字节后反序列化。
        raw = np.frombuffer(Path(path).read_bytes(), dtype=np.uint8)
        index = faiss.deserialize_index(raw)
        obj = cls.__new__(cls)
        obj._faiss = faiss
        obj._index = index
        obj.dim = int(index.d)
        return obj
