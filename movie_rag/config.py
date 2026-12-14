"""集中式配置：所有可调参数都从环境变量读取，方便部署与网页端覆盖。

环境变量一览（全部可选，除 DEEPSEEK_API_KEY 外都有默认值）：
    MOVIERAG_DATA            数据文件路径，默认 data/movies.json
    MOVIERAG_ARTIFACTS       索引产物目录，默认 artifacts/
    MOVIERAG_INCREMENTAL_DATA       增量库数据文件，默认 data/movies_incremental.json
    MOVIERAG_INCREMENTAL_ARTIFACTS  增量库索引产物目录，默认 artifacts/incremental
    MOVIERAG_ENABLE_INCREMENTAL     1 = 加载增量库（默认 1；增量索引缺失时自动降级为主库并告警）
    MOVIERAG_EMBED_MODEL     向量模型，默认 BAAI/bge-small-zh-v1.5
    MOVIERAG_QUERY_PREFIX    检索侧查询前缀；设为空字符串可关闭
    MOVIERAG_MODEL_CACHE     模型缓存目录（默认交给 HuggingFace 管理）
    MOVIERAG_LOCAL_ONLY      1 = 只从本地缓存加载模型（离线模式）
    MOVIERAG_TOP_K           默认召回条数，默认 5
    MOVIERAG_BASE_URL        生成接口地址，默认 https://api.deepseek.com
    MOVIERAG_MODEL           生成模型，默认 deepseek-chat
    MOVIERAG_TEMPERATURE     采样温度，默认 0.2
    MOVIERAG_TIMEOUT         请求超时秒数，默认 60
    DEEPSEEK_API_KEY         生成模型 API Key（也接受 OPENAI_API_KEY 作为兜底）
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_QUERY_PREFIX = "为这个句子生成表示以用于检索相关文章："


def _env(name: str, default: str | None = None) -> str | None:
    value = os.getenv(name)
    if value is None or value.strip() == "":
        return default
    return value.strip()


def _env_bool(name: str, default: bool = False) -> bool:
    value = _env(name)
    if value is None:
        return default
    return value.lower() in {"1", "true", "yes", "on"}


def _env_float(name: str, default: float) -> float:
    value = _env(name)
    if value is None:
        return default
    try:
        return float(value)
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    data_path: Path
    artifact_dir: Path
    incremental_data_path: Path
    incremental_artifact_dir: Path
    enable_incremental: bool
    embed_model: str
    query_prefix: str
    model_cache_dir: Path | None
    local_files_only: bool
    top_k: int
    base_url: str
    chat_model: str
    api_key: str | None
    temperature: float
    timeout: float

    @property
    def has_api_key(self) -> bool:
        return bool(self.api_key)


def load_settings(
    data_path: str | Path | None = None,
    artifact_dir: str | Path | None = None,
    api_key: str | None = None,
) -> Settings:
    """构造配置。显式传参优先于环境变量，环境变量优先于默认值。"""
    prefix = os.getenv("MOVIERAG_QUERY_PREFIX")
    query_prefix = DEFAULT_QUERY_PREFIX if prefix is None else prefix.strip()

    cache = _env("MOVIERAG_MODEL_CACHE")

    return Settings(
        data_path=Path(data_path or _env("MOVIERAG_DATA", str(PROJECT_ROOT / "data" / "movies.json"))),
        artifact_dir=Path(artifact_dir or _env("MOVIERAG_ARTIFACTS", str(PROJECT_ROOT / "artifacts"))),
        incremental_data_path=Path(
            _env("MOVIERAG_INCREMENTAL_DATA", str(PROJECT_ROOT / "data" / "movies_incremental.json"))
        ),
        incremental_artifact_dir=Path(
            _env("MOVIERAG_INCREMENTAL_ARTIFACTS", str(PROJECT_ROOT / "artifacts" / "incremental"))
        ),
        enable_incremental=_env_bool("MOVIERAG_ENABLE_INCREMENTAL", True),
        embed_model=_env("MOVIERAG_EMBED_MODEL", "BAAI/bge-small-zh-v1.5"),
        query_prefix=query_prefix,
        model_cache_dir=Path(cache) if cache else None,
        local_files_only=_env_bool("MOVIERAG_LOCAL_ONLY"),
        top_k=int(_env("MOVIERAG_TOP_K", "5")),
        base_url=_env("MOVIERAG_BASE_URL", "https://api.deepseek.com"),
        chat_model=_env("MOVIERAG_MODEL", "deepseek-chat"),
        api_key=api_key or _env("DEEPSEEK_API_KEY") or _env("OPENAI_API_KEY"),
        temperature=_env_float("MOVIERAG_TEMPERATURE", 0.2),
        timeout=_env_float("MOVIERAG_TIMEOUT", 60.0),
    )
