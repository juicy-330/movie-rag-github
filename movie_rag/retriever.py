"""检索层：语义 top-k 召回 + 元数据过滤 + 去重。

过滤策略说明（这部分是有意为之，不是偷懒）：
- Faiss IndexFlatIP 本身不支持元数据过滤，常见做法是"先过滤再检索"或"先检索再过滤"；
  这里采用"过滤后在全量精确结果中选取"，因为语料仅数百条，扫描成本可忽略，
  好处是过滤后的 top-k 一定是精确 top-k，不会因为近似检索而漏掉符合条件的高分结果。
- 过滤字段是否可用按数据实际情况判断：源数据没有类型/年份时，相关过滤条件会被
  记入 ignored_filters 并显式告警，而不是悄悄当作"无过滤"或直接返回空结果。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable

from .data import Movie, build_chunk_text
from .indexer import IndexBundle

SUPPORTED_FILTERS = {"min_rating", "max_rating", "rank_max", "year_range", "genres"}
SORT_OPTIONS = {"relevance", "rating"}


@dataclass(frozen=True)
class Hit:
    movie: Movie
    score: float

    def to_dict(self) -> dict[str, Any]:
        data = self.movie.to_source()
        data["similarity"] = round(float(self.score), 4)
        return data

    def describe(self) -> str:
        rating = f"{self.movie.rating:.1f}" if self.movie.rating is not None else "评分缺失"
        return f"{self.movie.title}（{rating}） {self.score:.4f}"


@dataclass
class RetrievalResult:
    query: str
    hits: list[Hit] = field(default_factory=list)
    applied_filters: dict[str, Any] = field(default_factory=dict)
    ignored_filters: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    scanned: int = 0
    # 路由信息由 router.QueryRouter 填写；直接用 Retriever.search 时为空
    route: list[str] = field(default_factory=list)
    route_reason: str = ""
    # 对比问题标记（问题同时命中多部影片）；由 router.QueryRouter 填写
    comparison: bool = False

    def titles(self) -> list[str]:
        return [h.movie.title for h in self.hits]

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "hits": [h.to_dict() for h in self.hits],
            "applied_filters": self.applied_filters,
            "ignored_filters": self.ignored_filters,
            "warnings": self.warnings,
            "scanned": self.scanned,
            "route": self.route,
            "route_reason": self.route_reason,
            "comparison": self.comparison,
        }


def _split_terms(value: Any) -> list[str]:
    if isinstance(value, str):
        raw = [value]
    elif isinstance(value, Iterable):
        raw = list(value)
    else:
        raise ValueError(f"genres 过滤值应为字符串或字符串列表，实际为 {type(value).__name__}")
    terms = [str(v).strip() for v in raw if str(v).strip()]
    if not terms:
        raise ValueError("genres 过滤值不能为空")
    return terms


def _parse_year_range(value: Any) -> tuple[int, int]:
    if isinstance(value, (list, tuple)) and len(value) == 2:
        start, end = int(value[0]), int(value[1])
    elif isinstance(value, str) and "-" in value:
        start, end = (int(x) for x in value.split("-", 1))
    else:
        raise ValueError("year_range 应为 (起始年, 结束年) 或 '1990-2005'")
    if start > end:
        start, end = end, start
    return start, end


def normalize_filters(filters: dict[str, Any] | None) -> dict[str, Any]:
    """校验并规范化过滤条件；未知键直接报错，避免"以为过滤了其实没过滤"。"""
    if not filters:
        return {}
    unknown = set(filters) - SUPPORTED_FILTERS
    if unknown:
        raise ValueError(f"不支持的过滤字段：{sorted(unknown)}；可用：{sorted(SUPPORTED_FILTERS)}")

    normalized: dict[str, Any] = {}
    for key, value in filters.items():
        if key in {"min_rating", "max_rating"}:
            normalized[key] = float(value)
        elif key == "rank_max":
            normalized[key] = int(value)
        elif key == "year_range":
            normalized[key] = _parse_year_range(value)
        elif key == "genres":
            normalized[key] = _split_terms(value)
    return normalized


def _genre_matches(movie_genres: tuple[str, ...], wanted: list[str]) -> bool:
    """OR 语义：任一过滤词命中任一类型即通过。"""
    for term in wanted:
        for genre in movie_genres:
            if term == genre or term in genre or genre in term:
                return True
    return False


class Retriever:
    def __init__(self, bundle: IndexBundle, default_top_k: int = 5) -> None:
        self.bundle = bundle
        self.default_top_k = default_top_k

    def _datasets_flags(self) -> dict[str, bool]:
        movies = self.bundle.movies
        return {
            "year": any(m.year is not None for m in movies),
            "genres": any(m.genres for m in movies),
        }

    def search(
        self,
        query: str,
        top_k: int | None = None,
        filters: dict[str, Any] | None = None,
        sort_by: str = "relevance",
        min_similarity: float = 0.0,
    ) -> RetrievalResult:
        query = (query or "").strip()
        if not query:
            raise ValueError("查询问题不能为空")
        if sort_by not in SORT_OPTIONS:
            raise ValueError(f"sort_by 仅支持 {sorted(SORT_OPTIONS)}")

        top_k = int(top_k or self.default_top_k)
        if top_k <= 0:
            raise ValueError("top_k 必须为正整数")

        filters = normalize_filters(filters)
        embedder = self.bundle.embedder
        if embedder is None:
            raise RuntimeError("该 IndexBundle 未加载 encoder，无法编码查询")

        result = RetrievalResult(query=query)

        # 判断哪些过滤条件在这份数据上真正可用
        flags = self._datasets_flags()
        effective: dict[str, Any] = {}
        for key, value in filters.items():
            if key in {"year_range"} and not flags["year"]:
                result.ignored_filters.append(key)
                result.warnings.append(
                    "当前数据没有「年份」字段，year_range 过滤未生效，已退化为纯语义检索"
                )
                continue
            if key == "genres" and not flags["genres"]:
                result.ignored_filters.append(key)
                result.warnings.append(
                    "当前数据没有「类型」字段，genres 过滤未生效，已退化为纯语义检索"
                    "（用类型词直接检索，命中的是短评/片名语义相近的作品）"
                )
                continue
            effective[key] = value
        result.applied_filters = effective

        def passes(movie: Movie) -> bool:
            if "min_rating" in effective:
                if movie.rating is None or movie.rating < effective["min_rating"]:
                    return False
            if "max_rating" in effective:
                if movie.rating is None or movie.rating > effective["max_rating"]:
                    return False
            if "rank_max" in effective and movie.rank > effective["rank_max"]:
                return False
            if "year_range" in effective:
                if movie.year is None:
                    return False
                start, end = effective["year_range"]
                if not (start <= movie.year <= end):
                    return False
            if "genres" in effective:
                if not _genre_matches(movie.genres, effective["genres"]):
                    return False
            return True

        # 有过滤条件时全量精确扫描；无过滤时扩大召回池后截断
        scan_k = self.bundle.store.size if effective else min(
            self.bundle.store.size, max(top_k * 4, 20)
        )
        scores, positions = self.bundle.store.search(embedder.encode_query(query), scan_k)
        result.scanned = int(len(positions))

        seen: set[str] = set()
        ordered: list[Hit] = []
        for score, pos in zip(scores, positions):
            if pos < 0:
                continue
            movie = self.bundle.movies[int(pos)]
            if movie.movie_id in seen:
                continue  # 去重：同一部电影只保留最高分那条
            if score < min_similarity:
                # 低于门槛视作"资料库不相关"，用于兜住域外问题
                continue
            if not passes(movie):
                continue
            seen.add(movie.movie_id)
            ordered.append(Hit(movie=movie, score=float(score)))
            if sort_by == "relevance" and len(ordered) >= top_k:
                break

        if sort_by == "rating":
            ordered.sort(
                key=lambda h: (h.movie.rating if h.movie.rating is not None else -1.0, h.score),
                reverse=True,
            )
            ordered = ordered[:top_k]

        result.hits = ordered
        if not ordered:
            result.warnings.append("未检索到符合条件的电影")
        return result

    def chunk_rows(self) -> list[dict[str, Any]]:
        """导出 (电影, 文本块) 供人工核对切分质量。"""
        return [
            {"movie": m.to_record(), "text": build_chunk_text(m)}
            for m in self.bundle.movies
        ]
