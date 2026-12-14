"""电影知识问答 RAG 核心。

典型用法：
    from movie_rag import get_engine
    engine = get_engine()
    engine.retrieve("有什么好看的科幻电影")
    engine.ask("《肖申克的救赎》讲了什么")
"""

from .config import Settings, load_settings
from .data import Movie, build_chunk_text, dataset_stats, load_movies
from .embedder import TextEmbedder
from .engine import RagEngine, get_engine
from .generator import (
    APIError,
    AuthError,
    BalanceError,
    ChatClient,
    GenerationError,
    MissingAPIKeyError,
    raise_for_status,
)
from .guardrails import (
    ANSWER_SCHEMA,
    compute_metrics,
    find_uncited_claims,
    run_guarded,
    validate_payload,
)
from .indexer import IndexBundle, build_index, index_exists, load_index
from .prompt import SYSTEM_PROMPT, build_messages
from .retriever import Hit, Retriever, RetrievalResult
from .vector_store import FaissIndex

__version__ = "0.2.0"

__all__ = [
    "Settings",
    "load_settings",
    "Movie",
    "load_movies",
    "build_chunk_text",
    "dataset_stats",
    "TextEmbedder",
    "FaissIndex",
    "IndexBundle",
    "build_index",
    "load_index",
    "index_exists",
    "Hit",
    "Retriever",
    "RetrievalResult",
    "SYSTEM_PROMPT",
    "build_messages",
    "ChatClient",
    "APIError",
    "AuthError",
    "BalanceError",
    "raise_for_status",
    "MissingAPIKeyError",
    "GenerationError",
    "RagEngine",
    "get_engine",
    "ANSWER_SCHEMA",
    "validate_payload",
    "find_uncited_claims",
    "run_guarded",
    "compute_metrics",
]
