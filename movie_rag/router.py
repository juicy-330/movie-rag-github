"""查询路由层：规则决定检索主库（Top250）/ 增量库（新片）/ 双库并检。

为什么用规则而不是让大模型判断路由？
- 规则可测试、可解释、可复现：每次检索走了哪个库、为什么，都能写进返回结构与日志；
- 判断错误时行为可预测（比如误把榜单问题路由到增量库，也只是召回不到排名资料），
  而让模型做路由决策会引入额外的不确定性与一次额外调用。

路由优先级（从高到低，先命中先停）：
    1. filters 含 rank_max            → 仅主库（增量库没有排名语义）
    2. 命中多部影片（对比问题）        → 按命中的库双库并检
    3. 问题命中主库片名（精确子串）    → 仅主库
    4. 问题命中增量库片名（精确子串）  → 仅增量库
    5. 含 Top250/榜单/排名类关键词    → 仅主库
    6. 含 新片/新上映/年份类关键词    → 仅增量库
    7. 其他                          → 双库并检，按相似度合并

合并规则：
- 两库各自检索（库内沿用 Retriever 的过滤与去重），合并时按余弦相似度排序；
- 同一 movie_id（即同一豆瓣 subject）只保留主库那条，主库优先；
- 某个库不可用时自动降级为另一库并写入 warning，不阻塞检索。
"""

from __future__ import annotations

import re
from typing import Any

from .indexer import IndexBundle
from .retriever import Hit, RetrievalResult, Retriever

# 榜单类意图：出现即只查主库（新片没有榜单排名）
TOP250_RE = re.compile(
    r"top\s*250|豆瓣\s*250|榜单|排行|排名|第\s*\d+\s*名|第几名|前\s*\d+\s*名|前几名|榜首",
    re.IGNORECASE,
)
# 问题中直接写明名次的："Top250 前 5 名是哪些""第 1 名是谁" → 合成 rank_max 过滤
RANK_FILTER_RE = re.compile(r"前\s*(\d{1,3})\s*名|第\s*(\d{1,3})\s*名")
# 新片类意图：出现即只查增量库
NEW_MOVIE_RE = re.compile(r"新片|新上映|最近上映|正在上映|院线|刚上映|今年|去年|最新|20(2[4-9])")
# 推荐类意图：开放式推荐（非事实题）。命中时对召回施加评分下限
RECOMMEND_RE = re.compile(r"推荐|几部|值得|好看|有哪些|有什么好|看什么|片单")
# 推荐类评分下限：7.0。依据豆瓣产品口径（≥7 分为"值得看"，≥8 分为"佳片"），
# 主库 Top250 天然下限 8.4 不受影响，只拦截增量库中口碑平庸（<7）与无评分（null，
# 无法证明质量）的条目；事实题（含具体片名的提问）不命中该意图，不受影响。
RECOMMEND_MIN_RATING = 7.0

_STRIP_RE = re.compile(r"[\s《》〈〉「」『』·：:，,。.？?！!（）()\-—~～]")


def _norm(text: Any) -> str:
    """片名归一化：去书名号/标点/空白，便于做"问题包含片名"的子串判断。"""
    return _STRIP_RE.sub("", str(text or "")).lower()


def _title_index(movies) -> dict[str, str]:
    """归一化片名 → 原始片名。增量库额外收 original_title，便于按英文原名提问。"""
    index: dict[str, str] = {}
    for movie in movies:
        for name in (movie.title, getattr(movie, "original_title", "")):
            key = _norm(name)
            if len(key) >= 2 and key not in index:
                index[key] = movie.title
    return index


def _title_ids(movies) -> dict[str, str]:
    """归一化片名 → movie_id，用于把多个命中的片名按影片去重（同一部的中英文名算一部）。"""
    ids: dict[str, str] = {}
    for movie in movies:
        for name in (movie.title, getattr(movie, "original_title", "")):
            key = _norm(name)
            if len(key) >= 2 and key not in ids:
                ids[key] = movie.movie_id
    return ids


class QueryRouter:
    """双库路由检索器。某个库传 None 表示该库不可用，路由会自动降级。"""

    def __init__(
        self,
        main_retriever: Retriever | None,
        incremental_retriever: Retriever | None,
        default_top_k: int = 5,
    ) -> None:
        self.main = main_retriever
        self.incremental = incremental_retriever
        self.default_top_k = int(default_top_k or 5)
        self._main_titles = _title_index(main_retriever.bundle.movies) if main_retriever else {}
        self._inc_titles = _title_index(incremental_retriever.bundle.movies) if incremental_retriever else {}
        self._main_ids = _title_ids(main_retriever.bundle.movies) if main_retriever else {}
        self._inc_ids = _title_ids(incremental_retriever.bundle.movies) if incremental_retriever else {}

    # ---------- 片名匹配 ----------
    def _match_titles(self, query_norm: str) -> tuple[dict[str, str], set[str]]:
        """在归一化问题中找命中的片名。

        返回 (movie_id → 片名, 涉及的库)。同一部影片的中英文名重复命中只算一部；
        命中顺序按片名在问题中的位置排列，便于路由说明按提问顺序展示。

        系列片序号排除：命中片名后紧跟数字（如"阿凡达5"⊃"阿凡达"、"流浪地球3"），
        说明用户问的是带序号的系列新作而非库内这一部，跳过该命中，避免库外续作
        被误判成"命中库内片"甚至误触发对比路由。
        """
        found: list[tuple[int, str, str, str]] = []  # (位置, 库, 片名, movie_id)
        for lib, titles, ids in (
            ("main", self._main_titles, self._main_ids),
            ("incremental", self._inc_titles, self._inc_ids),
        ):
            for key, title in titles.items():
                pos = query_norm.find(key)
                while pos >= 0:
                    next_char = query_norm[pos + len(key): pos + len(key) + 1]
                    if next_char.isdigit():
                        pos = query_norm.find(key, pos + 1)  # 同名多次出现，继续找不带序号的那处
                        continue
                    found.append((pos, lib, title, ids[key]))
                    break
        found.sort()
        matched: dict[str, str] = {}
        libs: set[str] = set()
        for _, lib, title, movie_id in found:
            matched.setdefault(movie_id, title)
            libs.add(lib)
        return matched, libs

    def is_comparison(self, query: str) -> bool:
        """问题是否同时涉及两部及以上不同影片（对比类问题的判定依据）。"""
        matched, _ = self._match_titles(_norm(query))
        return len(matched) >= 2

    # ---------- 路由决策 ----------
    def route(self, query: str, filters: dict[str, Any] | None = None) -> tuple[list[str], str]:
        query_norm = _norm(query)

        if filters and "rank_max" in filters:
            return ["main"], "过滤条件含 rank_max，仅检索主库（增量库无榜单排名）"

        matched, libs = self._match_titles(query_norm)
        if len(matched) >= 2:
            names = "《" + "》《".join(matched.values()) + "》"
            ordered = [lib for lib in ("main", "incremental") if lib in libs]
            return ordered, f"命中多部影片{names}，按对比问题双库并检"
        if "main" in libs:
            return ["main"], f"命中主库片名《{next(iter(matched.values()))}》"
        if "incremental" in libs:
            return ["incremental"], f"命中增量库片名《{next(iter(matched.values()))}》"

        if TOP250_RE.search(query or ""):
            return ["main"], "包含 Top250/榜单/排名类关键词，仅检索主库"

        if NEW_MOVIE_RE.search(query or ""):
            return ["incremental"], "包含新片/新上映类关键词，仅检索增量库"

        available = [name for name, r in (("main", self.main), ("incremental", self.incremental)) if r is not None]
        return available, "无明确意图，双库并检"

    # ---------- 检索 ----------
    def _with_rank_filter(self, query: str, filters: dict[str, Any] | None) -> dict[str, Any] | None:
        """从问题文本解析名次意图（"前 5 名""第 1 名"），合成 rank_max 过滤。

        只在用户没有显式传 rank_max 时生效；解析出的名次必须在 1–250 内。
        """
        if filters and "rank_max" in filters:
            return filters
        match = RANK_FILTER_RE.search(query or "")
        if not match:
            return filters
        n = int(match.group(1) or match.group(2))
        if not 1 <= n <= 250:
            return filters
        merged = dict(filters or {})
        merged["rank_max"] = n
        return merged

    def search(
        self,
        query: str,
        top_k: int | None = None,
        filters: dict[str, Any] | None = None,
        sort_by: str = "relevance",
        min_similarity: float = 0.0,
    ) -> RetrievalResult:
        top_k = int(top_k or self.default_top_k)
        filters = self._with_rank_filter(query, filters)
        libraries, reason = self.route(query, filters)
        if "rank_max" in (filters or {}):
            reason += f"；rank_max={filters['rank_max']}（由问题中的名次解析）"

        # 查询改写：问题命中片名（尤其英文原名）时，把对应中文片名注入检索词。
        # bge-small-zh 对纯英文 query 与中文文档的向量对齐较弱，注入中文片名可把
        # 目标条目拉进召回；泛查询（未命中任何片名）完全不受影响。
        matched_titles, _ = self._match_titles(_norm(query))
        inject = " ".join(f"《{t}》" for t in matched_titles.values() if t not in query)
        search_query = f"{query} {inject}".strip() if inject else query
        if inject:
            reason += f"；检索词已注入 {inject}"

        result = RetrievalResult(query=query)
        result.route = []
        result.route_reason = reason
        # 对比问题标记：供引擎抬高 top_k（两部电影都要进上下文）；带 rank_max 时不视为对比
        result.comparison = self.is_comparison(query) and "rank_max" not in (filters or {})

        # 增量库不可用时降级，不阻塞
        if "incremental" in libraries and self.incremental is None:
            result.warnings.append("增量库不可用，本次仅检索主库")
            libraries = [lib for lib in libraries if lib != "incremental"]
        if "main" in libraries and self.main is None:
            result.warnings.append("主库不可用，本次仅检索增量库")
            libraries = [lib for lib in libraries if lib != "main"]
        if not libraries:
            result.warnings.append("没有可用的资料库")
            return result

        result.route = list(libraries)
        # 排序模式需要更大的召回池；无过滤时 Retriever 内部会自动扩大扫描范围
        per_k = top_k * 4 if sort_by == "rating" else top_k * 2

        merged: list[Hit] = []
        seen: set[str] = set()
        for name in libraries:
            retriever = self.main if name == "main" else self.incremental
            sub = retriever.search(
                search_query,
                top_k=per_k,
                filters=filters,
                sort_by="relevance",
                min_similarity=min_similarity,
            )
            # 聚合两库的过滤与告警信息，保留主库优先的去重语义
            for key, value in sub.applied_filters.items():
                result.applied_filters.setdefault(key, value)
            for warning in sub.ignored_filters:
                if warning not in result.ignored_filters:
                    result.ignored_filters.append(warning)
            for warning in sub.warnings:
                tagged = f"[{name}] {warning}"
                if tagged not in result.warnings:
                    result.warnings.append(tagged)
            result.scanned += sub.scanned

            for hit in sub.hits:
                if hit.movie.movie_id in seen:
                    continue  # 同一豆瓣条目只保留先到的那条（主库优先）
                seen.add(hit.movie.movie_id)
                merged.append(hit)

        if sort_by == "rating":
            merged.sort(
                key=lambda h: (h.movie.rating if h.movie.rating is not None else -1.0, h.score),
                reverse=True,
            )
        else:
            merged.sort(key=lambda h: h.score, reverse=True)
        # 推荐类召回质量门槛：开放式推荐不允许口碑平庸（<7.0）或无评分的条目占据
        # 名额；过滤发生在排序后、截断前，好片自动补位。事实题不命中推荐意图，
        # 不受影响（如单独询问《试探》评分仍正常召回）。
        if RECOMMEND_RE.search(query):
            before = len(merged)
            merged = [
                h for h in merged
                if h.movie.rating is not None and h.movie.rating >= RECOMMEND_MIN_RATING
            ]
            result.applied_filters["recommend_min_rating"] = RECOMMEND_MIN_RATING
            if len(merged) < before:
                result.warnings.append(
                    f"推荐类召回过滤：{before - len(merged)} 条评分低于 {RECOMMEND_MIN_RATING}（或无评分）的条目已剔除"
                )
        result.hits = merged[:top_k]
        if not result.hits:
            result.warnings.append("未检索到符合条件的电影")
        return result

    # ---------- 供前端/调试展示 ----------
    def library_sizes(self) -> dict[str, int]:
        return {
            "main": self.main.bundle.store.size if self.main else 0,
            "incremental": self.incremental.bundle.store.size if self.incremental else 0,
        }
