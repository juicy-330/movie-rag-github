"""引擎门面：对外只暴露 retrieve / ask 两个动作，网页或 CLI 都从这里接入。

返回结构（ask）：
    {
      "answer": str,               # 带 [编号] 的答案
      "used_sources": [int],       # 模型自报引用的来源编号（1 起）
      "refused": bool,             # 资料不足时模型应置 true
      "reason": str,               # 拒答原因 / 降级说明
      "sources": [ {...} ],        # 与答案中的 [编号] 一一对应，index 从 1 开始
      "query": str,
      "generated": bool,           # False 表示未调用大模型（无召回结果时的兜底说明）
      "format_ok": bool,           # 输出是否通过 JSON 契约校验（不代表服务端强制过结构化）
      "structured": bool,          # 本次成功调用是否真的带了 response_format
      "format_source": str,        # structured / prompt_only / text_fallback
      "attempts": int,             # 生成调用次数（1=一次通过，2=回执重试过）
      "citation_valid": bool,      # 引用编号是否全部在 1..len(sources) 内
      "uncited_claims": [ {...} ], # 提到片名但未列入 used_sources 的来源
      "model": str,
      "retrieval": {...},          # 召回细节：分数、路由（route/route_reason）、生效/被忽略的过滤条件
      "warnings": [ str ]          # 带 [retrieval]/[format]/[citation] 分类前缀
    }
"""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Any

from .config import Settings, load_settings
from .data import Movie
from .generator import ChatClient, GenerationError, MissingAPIKeyError
from .guardrails import GuardResult, compute_metrics, run_guarded
from .indexer import IndexBundle, load_index
from .prompt import build_messages
from .retriever import RetrievalResult, Retriever
from .router import QueryRouter

NO_HIT_ANSWER = "现有资料库中没有检索到与该问题相关的电影，因此无法作答。"
# 对比类问题需要两部电影同时进上下文，抬高召回条数
COMPARISON_TOP_K = 8
# 多轮追问：查询改写器（指代消解）
REWRITE_SYSTEM = (
    "你是电影问答系统的查询改写器。给定对话历史和用户最新问题，"
    "把最新问题改写成一条独立、可单独检索的中文查询。规则：\n"
    "1. 最新问题本身完整独立、不依赖上文时，直接输出原问题；\n"
    "2. 问题含指代（它/那部/这个/上面/其 等）时，用具体影片名替换指代："
    "默认指代最近一轮对话中提到的影片（用户刚问过/助手刚回答过的那部），"
    "除非用户明确换了话题且新话题里另有影片；若指代的是类型（如“那类电影”），替换成具体类型词；\n"
    "3. 指代对象无法唯一确定（历史里从头到尾没有任何影片可指）时，"
    "输出 AMBIGUOUS: 加一句给用户的中文反问，例如“请问您指的是哪部影片？”，不要猜测；\n"
    "4. 只输出一行：REWRITE: <查询> 或 AMBIGUOUS: <反问>，不要任何解释。"
)
# 改写只看最近 N 轮，避免上下文越滚越长
REWRITE_MAX_TURNS = 6
# 改写结果里不允许再出现的裸指代（防御模型没改干净）
_PRONOUN_RE = re.compile(r"^(它|他|她|它们|那部|这部|这个|那个|上面|其)")
AMBIGUOUS_FALLBACK = "请问您指的是哪部影片？可以说出片名，我再来查询。"


class RagEngine:
    def __init__(
        self,
        settings: Settings | None = None,
        bundle: IndexBundle | None = None,
        top_k: int | None = None,
    ) -> None:
        self.settings = settings or load_settings()
        self._bundle = bundle
        self._incremental_bundle: IndexBundle | None = None
        self._incremental_loaded = False
        self.default_top_k = top_k or self.settings.top_k
        self._client: ChatClient | None = None

    # ---------- 资源加载 ----------
    @property
    def bundle(self) -> IndexBundle:
        if self._bundle is None:
            self._bundle = load_index(self.settings)
            self._bundle.ensure_embedder(self.settings)
        elif self._bundle.embedder is None:
            self._bundle.ensure_embedder(self.settings)
        return self._bundle

    @property
    def incremental_bundle(self) -> IndexBundle | None:
        """增量库索引；缺失或未开启时返回 None，检索自动降级为主库。

        向量模型与主库共享同一实例，避免同一进程加载两份 bge 模型。
        """
        if not self.settings.enable_incremental:
            return None
        if self._incremental_loaded:
            return self._incremental_bundle
        self._incremental_loaded = True
        try:
            inc = load_index(self.settings, with_embedder=False, dataset_kind="incremental")
            inc.embedder = self.bundle.embedder
            self._incremental_bundle = inc
        except FileNotFoundError:
            self._incremental_bundle = None
        return self._incremental_bundle

    @property
    def client(self) -> ChatClient:
        if self._client is None:
            self._client = ChatClient(self.settings)
        return self._client

    @property
    def movies(self) -> list[Movie]:
        return self.bundle.movies

    @property
    def incremental_movies(self) -> list[Movie]:
        inc = self.incremental_bundle
        return list(inc.movies) if inc else []

    def retriever(self, top_k: int | None = None) -> QueryRouter:
        """双库路由检索器：主库 + 增量库（不可用时自动降级）。"""
        k = top_k or self.default_top_k
        inc = self.incremental_bundle
        return QueryRouter(
            Retriever(self.bundle, default_top_k=k),
            Retriever(inc, default_top_k=k) if inc else None,
            default_top_k=k,
        )

    # ---------- 核心动作 ----------
    def _rewrite_query(self, question: str, history: list[dict[str, Any]]) -> tuple[str | None, str | None]:
        """多轮追问的指代消解：返回 (改写查询, 反问句)。二者必有一个为 None。

        返回 (None, 反问) 表示指代不明，应反问用户而不是硬猜；
        返回 (查询, None) 表示改写成功（问题独立时不改写，原样返回）。
        改写调用失败时抛异常，由 ask() 降级为原问题检索。
        """
        lines: list[str] = []
        for turn in history[-REWRITE_MAX_TURNS:]:
            q = str(turn.get("q") or "").strip()
            a = str(turn.get("a") or "").strip()[:160]
            if q:
                lines.append(f"用户：{q}\n助手：{a}")
        user = (
            "对话历史：\n" + ("\n".join(lines) if lines else "（无，这是第一轮）")
            + f"\n\n最新问题：{question}\n改写结果："
        )
        raw = str(self.client.chat(REWRITE_SYSTEM, user) or "").strip()
        amb = re.search(r"AMBIGUOUS\s*[:：]\s*(.+)", raw)
        if amb:
            return None, amb.group(1).strip() or AMBIGUOUS_FALLBACK
        rewr = re.search(r"REWRITE\s*[:：]\s*(.+)", raw)
        rewritten = (rewr.group(1) if rewr else raw.splitlines()[0] if raw else "").strip()
        # 防御：改写结果仍以裸指代开头，说明模型没替换成功 → 宁可反问也不硬猜
        if _PRONOUN_RE.match(rewritten):
            return None, AMBIGUOUS_FALLBACK
        return (rewritten or question), None

    def retrieve(
        self,
        question: str,
        top_k: int | None = None,
        filters: dict[str, Any] | None = None,
        sort_by: str = "relevance",
        min_similarity: float = 0.0,
    ) -> RetrievalResult:
        return self.retriever(top_k).search(
            question,
            top_k=top_k,
            filters=filters,
            sort_by=sort_by,
            min_similarity=min_similarity,
        )

    def prepare(
        self,
        question: str,
        top_k: int | None = None,
        filters: dict[str, Any] | None = None,
        sort_by: str = "relevance",
        min_similarity: float = 0.0,
    ) -> tuple[RetrievalResult, list[dict[str, str]]]:
        """只做召回 + prompt 组装，不调用大模型（无 Key 时用它验证链路）。"""
        router = self.retriever(top_k)
        effective_top_k = top_k
        if effective_top_k is None and router.is_comparison(question):
            effective_top_k = COMPARISON_TOP_K
        result = router.search(
            question,
            top_k=effective_top_k,
            filters=filters,
            sort_by=sort_by,
            min_similarity=min_similarity,
        )
        messages = build_messages(question, result.hits)
        return result, messages

    def ask(
        self,
        question: str,
        top_k: int | None = None,
        filters: dict[str, Any] | None = None,
        sort_by: str = "relevance",
        min_similarity: float = 0.0,
        retry_original: bool = False,
        history: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        # 多轮追问：有历史时先做指代消解改写；指代不明则反问，不硬猜、不检索。
        # 无历史但问题以裸指代开头（“它的导演是谁？”）同样无法确定对象，直接反问。
        rewritten: str | None = None
        clarify: str | None = None
        rewrite_warning: str | None = None
        if history:
            try:
                rewritten, clarify = self._rewrite_query(question, history)
            except MissingAPIKeyError:
                rewrite_warning = "[rewrite] 未配置 API Key，跳过查询改写，按原问题检索"
            except Exception as exc:
                rewrite_warning = f"[rewrite] 查询改写失败（{type(exc).__name__}），按原问题检索"
        elif _PRONOUN_RE.match(question.strip()):
            clarify = AMBIGUOUS_FALLBACK

        if clarify:
            payload = self._base_payload(question, min_similarity)
            payload.update(
                answer=clarify,
                clarify=True,
                generated=False,
                format_ok=True,
                used_sources=[],
                sources=[],
                retrieval={
                    "top_k": 0,
                    "scanned": 0,
                    "min_similarity": min_similarity,
                    "route": [],
                    "route_reason": "指代不明，反问澄清（未检索）",
                    "rewritten_query": None,
                    "hits": [],
                },
            )
            if rewrite_warning:
                payload["warnings"].append(rewrite_warning)
            return payload

        effective_question = rewritten or question
        result, messages = self.prepare(
            effective_question,
            top_k=top_k,
            filters=filters,
            sort_by=sort_by,
            min_similarity=min_similarity,
        )
        sources = self._sources(result)
        warnings = [f"[retrieval] {w}" for w in result.warnings]

        payload = self._base_payload(question, min_similarity)
        payload["sources"] = sources
        payload["retrieval"].update(
            top_k=len(result.hits),
            scanned=result.scanned,
            route=result.route,
            route_reason=result.route_reason,
            comparison=result.comparison,
            rewritten_query=rewritten,
            applied_filters=result.applied_filters,
            ignored_filters=result.ignored_filters,
            hits=[{"title": h.movie.title, "similarity": round(h.score, 4)} for h in result.hits],
        )

        if not result.hits:
            payload.update(
                answer=NO_HIT_ANSWER,
                refused=True,
                reason="未召回相关资料",
                format_ok=True,
            )
            return payload

        self.client.warnings.clear()
        guard = run_guarded(self.client, messages, sources, retry_original=retry_original)
        payload.update(self._guard_fields(guard))
        payload["generated"] = True
        payload["warnings"] = warnings + self.client.warnings + guard.warnings
        if rewrite_warning:
            payload["warnings"].append(rewrite_warning)
        if guard.uncited_claims:
            mentioned = [c["title"] for c in guard.uncited_claims]
            payload["warnings"].append(f"[citation] 答案提到了但未列入 used_sources：{mentioned}")
        return payload

    # ---------- 辅助 ----------
    def _base_payload(self, question: str, min_similarity: float) -> dict[str, Any]:
        return {
            "query": question,
            "answer": "",
            "used_sources": [],
            "refused": False,
            "reason": "",
            "sources": [],
            "generated": False,
            "format_ok": False,
            "structured": False,
            "format_source": "",
            "attempts": 0,
            "citation_valid": True,
            "uncited_claims": [],
            "clarify": False,
            "model": self.settings.chat_model,
            "retrieval": {
                "min_similarity": min_similarity,
            },
            "warnings": [],
        }

    @staticmethod
    def _guard_fields(guard: GuardResult) -> dict[str, Any]:
        return {
            "answer": guard.answer,
            "used_sources": guard.used_sources,
            "refused": guard.refused,
            "reason": guard.reason,
            "format_ok": guard.format_ok,
            "structured": guard.structured,
            "format_source": guard.format_source,
            "attempts": guard.attempts,
            "citation_valid": guard.citation_valid,
            "uncited_claims": guard.uncited_claims,
        }

    @staticmethod
    def _sources(result: RetrievalResult) -> list[dict[str, Any]]:
        sources: list[dict[str, Any]] = []
        for i, hit in enumerate(result.hits, start=1):
            item = hit.movie.to_source(index=i)
            item["similarity"] = round(float(hit.score), 4)
            sources.append(item)
        return sources


@lru_cache(maxsize=1)
def get_engine() -> RagEngine:
    """网页端可直接复用：首次调用加载索引与模型，之后进程内共享。"""
    return RagEngine()


__all__ = [
    "RagEngine",
    "get_engine",
    "QueryRouter",
    "MissingAPIKeyError",
    "GenerationError",
    "compute_metrics",
    "load_index",
]
