"""数据层：读取 JSON → 字段清洗与规范化 → 一部电影一条知识块。

主库 data/movies.json：250 条豆瓣 Top250 榜单快照，rank 1–250 有效；
增量库 data/movies_incremental.json：豆瓣非榜单条目（按 subject_id 抓取的新片等），
无榜单排名，与主库独立存储、独立索引，避免污染 Top250 的 rank 与榜单口径。

源数据实测字段（250 条，来自豆瓣 Top250 列表页爬取）：
    rank(int) / title(str) / url(str) / director(str) / score(str)
    / comment_count(str) / summary(str，115 条为空)

源数据最初没有类型(genre)、年份(year)、演员(cast)字段。现在通过 scripts/fetch_genres.py
补齐 genres/year（见 README「数据字段说明」），仍支持可选 sidecar 覆盖；任何缺失都在
过滤层显式标记为"未生效"，绝不凭空猜测。
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

_SUBJECT_RE = re.compile(r"/subject/(\d+)")
_DIGITS_RE = re.compile(r"(\d+)")
# 爬虫把 "导演: xxx 主演: yyy" 截断时留下的脏尾巴，例如 "\xa0\xa0\xa0主..." / "&n..."
_TRUNC_MARKERS = ("主演", "主...", "主…", "主 ", "&nb", "&n", "&")


def _clean_person(raw: str) -> str:
    """清洗单个导演名：去掉 HTML 实体、不可见空白、以及爬虫截断残留。"""
    text = raw.replace("\xa0", " ").replace("\u3000", " ").replace("\u200b", " ")
    cut = len(text)
    for marker in _TRUNC_MARKERS:
        pos = text.find(marker)
        if pos != -1:
            cut = min(cut, pos)
    text = text[:cut]
    return text.strip(" /.,;，。…·").strip()


def parse_directors(raw: Any) -> tuple[str, ...]:
    """'A / B' → ['A', 'B']；空值 → ()。"""
    if not isinstance(raw, str) or not raw.strip():
        return ()
    cleaned: list[str] = []
    for part in raw.split("/"):
        name = _clean_person(part)
        if name and name not in cleaned:
            cleaned.append(name)
    return tuple(cleaned)


def parse_rating(raw: Any) -> float | None:
    """'9.7' → 9.7；无法解析 → None（不瞎补默认分）。"""
    if isinstance(raw, (int, float)):
        return float(raw)
    if not isinstance(raw, str):
        return None
    match = re.search(r"\d+(?:\.\d+)?", raw)
    return float(match.group()) if match else None


def parse_rating_count(raw: Any) -> int | None:
    """'3352717人评价' → 3352717。"""
    if isinstance(raw, int):
        return raw
    if not isinstance(raw, str):
        return None
    match = _DIGITS_RE.search(raw.replace(",", ""))
    return int(match.group()) if match else None


@dataclass(frozen=True)
class Movie:
    """一部电影 = 一条知识块。所有字段都已规范化，缺失值显式为 None / () / ''。

    source 取值：
        douban_top250   主库（豆瓣 Top250 榜单快照，rank 1–250 有效）
        douban_subject  增量库（豆瓣条目接口按 subject_id 抓取，无榜单排名）
    """

    movie_id: str
    rank: int
    title: str
    url: str
    directors: tuple[str, ...] = ()
    rating: float | None = None
    rating_count: int | None = None
    summary: str = ""
    year: int | None = None
    genres: tuple[str, ...] = ()
    source: str = "douban_top250"
    source_id: str = ""
    rating_scheme: str = "douban"
    rank_scope: str | None = "douban_top250"
    original_title: str = ""
    countries: tuple[str, ...] = ()
    durations: tuple[str, ...] = ()

    @property
    def is_top250(self) -> bool:
        return self.source == "douban_top250"

    @property
    def has_genre_metadata(self) -> bool:
        return bool(self.genres)

    def to_source(self, index: int | None = None) -> dict[str, Any]:
        """前端可直接渲染的出处条目。"""
        data: dict[str, Any] = {
            "title": self.title,
            "year": self.year,
            "rating": self.rating,
            "genres": list(self.genres),
            "directors": list(self.directors),
            "summary": self.summary,
            "url": self.url,
            "rank": self.rank if self.is_top250 else None,
            "movie_id": self.movie_id,
            "source": self.source,
            "source_id": self.source_id,
            "is_top250": self.is_top250,
            "rating_scheme": self.rating_scheme,
            "rank_scope": self.rank_scope,
        }
        if self.original_title:
            data["original_title"] = self.original_title
        if index is not None:
            data["index"] = index
        return data

    def to_record(self) -> dict[str, Any]:
        return {
            "movie_id": self.movie_id,
            "rank": self.rank,
            "title": self.title,
            "url": self.url,
            "directors": list(self.directors),
            "rating": self.rating,
            "rating_count": self.rating_count,
            "summary": self.summary,
            "year": self.year,
            "genres": list(self.genres),
            "source": self.source,
            "source_id": self.source_id,
            "rating_scheme": self.rating_scheme,
            "rank_scope": self.rank_scope,
            "original_title": self.original_title,
            "countries": list(self.countries),
            "durations": list(self.durations),
        }

    @classmethod
    def from_record(cls, record: dict[str, Any]) -> "Movie":
        # 旧版主库 movies.jsonl 没有 source 等字段，这里按主库语义兜底，
        # 保证 artifacts/ 里的存量索引不需要重建即可继续加载。
        source = str(record.get("source") or "douban_top250")
        movie_id = str(record["movie_id"])
        return cls(
            movie_id=movie_id,
            rank=int(record.get("rank") or 0),
            title=str(record.get("title") or ""),
            url=str(record.get("url") or ""),
            directors=tuple(record.get("directors") or ()),
            rating=record.get("rating"),
            rating_count=record.get("rating_count"),
            summary=str(record.get("summary") or ""),
            year=record.get("year"),
            genres=tuple(record.get("genres") or ()),
            source=source,
            source_id=str(record.get("source_id") or (movie_id if source == "douban_top250" else "")),
            rating_scheme=str(record.get("rating_scheme") or "douban"),
            rank_scope=record.get("rank_scope") if record.get("rank_scope") is not None else ("douban_top250" if source == "douban_top250" else None),
            original_title=str(record.get("original_title") or ""),
            countries=tuple(record.get("countries") or ()),
            durations=tuple(record.get("durations") or ()),
        )


def normalize_movie(raw: dict[str, Any], fallback_rank: int, dataset_kind: str = "main") -> Movie:
    """把一条原始 JSON 记录转成 Movie，逐字段兜底。

    dataset_kind="main" 处理豆瓣 Top250 主库记录（行为与历史版本完全一致）；
    dataset_kind="incremental" 处理增量库记录：rank 恒为 0、rank_scope 为 None，
    绝不给新片编造榜单排名。
    """
    incremental = dataset_kind == "incremental"

    if incremental:
        rank = 0
    else:
        rank_raw = raw.get("rank", fallback_rank)
        try:
            rank = int(rank_raw)
        except (TypeError, ValueError):
            rank = fallback_rank

    title = str(raw.get("title") or "").strip() or f"未知影片（排名 {rank}）"
    url = str(raw.get("url") or "").strip()
    subject = _SUBJECT_RE.search(url)
    if incremental:
        movie_id = str(raw.get("source_id") or (subject.group(1) if subject else f"subj-{fallback_rank}"))
    else:
        movie_id = subject.group(1) if subject else f"rank-{rank}"

    summary = re.sub(r"\s+", " ", str(raw.get("summary") or "")).strip()

    genres_raw = raw.get("genres") or []
    if isinstance(genres_raw, str):
        genres_raw = re.split(r"[/,、|]", genres_raw)
    genres = tuple(dict.fromkeys(g.strip() for g in genres_raw if str(g).strip()))

    year_raw = raw.get("year")
    year: int | None
    try:
        year = int(str(year_raw)[:4]) if year_raw not in (None, "") else None
    except (TypeError, ValueError):
        year = None
    if year is not None and not (1880 <= year <= 2100):
        year = None

    source = "douban_subject" if incremental else "douban_top250"
    source_id = str(raw.get("source_id") or (movie_id if not incremental else movie_id))
    countries_raw = raw.get("countries") or []
    if isinstance(countries_raw, str):
        countries_raw = re.split(r"[/,、|]", countries_raw)
    durations_raw = raw.get("durations") or []
    if isinstance(durations_raw, str):
        durations_raw = re.split(r"[/,、|]", durations_raw)

    return Movie(
        movie_id=movie_id,
        rank=rank,
        title=title,
        url=url,
        directors=parse_directors(raw.get("director") or raw.get("directors")),
        rating=parse_rating(raw.get("score", raw.get("rating"))),
        rating_count=parse_rating_count(raw.get("comment_count", raw.get("rating_count"))),
        summary=summary,
        year=year,
        genres=genres,
        source=source,
        source_id=source_id,
        rating_scheme=str(raw.get("rating_scheme") or "douban"),
        rank_scope=None if incremental else str(raw.get("rank_scope") or "douban_top250"),
        original_title=str(raw.get("original_title") or "").strip(),
        countries=tuple(dict.fromkeys(str(c).strip() for c in countries_raw if str(c).strip())),
        durations=tuple(dict.fromkeys(str(d).strip() for d in durations_raw if str(d).strip())),
    )


def build_chunk_text(movie: Movie) -> str:
    """把结构化字段拼成用于向量化的可检索文本。

    设计意图：
    - 片名放在最前并保留书名号，强化"按片名提问"的精确匹配；
    - 导演中英文名都保留，便于按人名检索；
    - 评分/排名/年份/类型等结构化信息一并写入，让语义检索也能感知"高分/早期/类型"这类修饰语；
    - 缺失字段直接跳过，不填占位词，避免把噪声喂给向量模型。

    主库（douban_top250）分支与历史版本逐字节一致，保证存量索引与评测数字不受影响；
    增量库（douban_subject）分支不出现任何"Top250/排名"字样，且简介标签用
    "豆瓣简介"（intro）而不是主库的"豆瓣短评"（列表页一句话短评），两者语义不同。
    """
    parts: list[str] = [f"《{movie.title}》"]
    if movie.is_top250:
        if movie.summary:
            parts.append(f"豆瓣短评：{movie.summary.rstrip('。')}")
    else:
        parts.append("豆瓣条目（非Top250）")
        if movie.original_title and movie.original_title != movie.title:
            parts.append(f"原名：{movie.original_title}")
        if movie.summary:
            parts.append(f"豆瓣简介：{movie.summary.rstrip('。')}")
    if movie.directors:
        parts.append("导演：" + "、".join(movie.directors))
    if movie.rating is not None:
        parts.append(f"豆瓣评分{movie.rating:.1f}")
    if movie.rating_count is not None:
        parts.append(f"{movie.rating_count}人评价")
    if movie.is_top250:
        parts.append(f"豆瓣Top250排名第{movie.rank}名")
    if movie.year is not None:
        parts.append(f"年份：{movie.year}")
    if movie.genres:
        parts.append("类型：" + "/".join(movie.genres))
    return "；".join(parts) + "。"


def _load_augment(path: Path) -> dict[str, dict[str, Any]]:
    """可选 sidecar：{"片名": {"year": 1994, "genres": ["剧情","犯罪"]}}。"""
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"补充元数据文件应为 {{片名: {{...}}}} 结构：{path}")
    return payload


def load_movies(
    data_path: str | Path,
    augment_path: str | Path | None = None,
) -> list[Movie]:
    """加载并规范化电影数据。augment_path 用于在源数据缺字段时补充 year/genres。"""
    path = Path(data_path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        # 兼容 {"data": [...]} 之类的包裹结构
        for key in ("data", "movies", "items", "records"):
            if isinstance(payload.get(key), list):
                payload = payload[key]
                break
        else:
            raise ValueError(f"无法识别的数据结构：{path}")
    if not isinstance(payload, list):
        raise ValueError(f"数据文件应为记录列表：{path}")

    augment: dict[str, dict[str, Any]] = {}
    if augment_path:
        augment = _load_augment(Path(augment_path))

    movies: list[Movie] = []
    for i, raw in enumerate(payload, start=1):
        if not isinstance(raw, dict):
            continue
        merged = dict(raw)
        extra = augment.get(str(raw.get("title", "")).strip())
        if extra:
            merged.setdefault("year", extra.get("year"))
            merged.setdefault("genres", extra.get("genres"))
        movies.append(normalize_movie(merged, fallback_rank=i))

    movies.sort(key=lambda m: m.rank)
    return movies


def load_incremental_movies(data_path: str | Path) -> list[Movie]:
    """加载增量库（豆瓣非榜单条目）。记录无 rank，排序需确定：年份倒序 + 片名。"""
    path = Path(data_path)
    if not path.exists():
        return []
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        for key in ("data", "movies", "items", "records"):
            if isinstance(payload.get(key), list):
                payload = payload[key]
                break
        else:
            raise ValueError(f"无法识别的增量数据结构：{path}")
    if not isinstance(payload, list):
        raise ValueError(f"增量数据文件应为记录列表：{path}")

    movies: list[Movie] = []
    for i, raw in enumerate(payload, start=1):
        if not isinstance(raw, dict):
            continue
        if raw.get("is_top250") or raw.get("rank"):
            # 带 rank / 榜单标记的记录不属于增量库，跳过，防止污染榜单口径
            continue
        movies.append(normalize_movie(raw, fallback_rank=i, dataset_kind="incremental"))

    movies.sort(key=lambda m: (-(m.year or 0), m.title))
    return movies


def dataset_stats(movies: Iterable[Movie]) -> dict[str, Any]:
    """如实统计，用于构建日志与 README。"""
    movies = list(movies)
    total = len(movies)
    return {
        "total": total,
        "with_summary": sum(1 for m in movies if m.summary),
        "with_rating": sum(1 for m in movies if m.rating is not None),
        "with_year": sum(1 for m in movies if m.year is not None),
        "with_genres": sum(1 for m in movies if m.genres),
        "with_directors": sum(1 for m in movies if m.directors),
        "rating_min": min((m.rating for m in movies if m.rating is not None), default=None),
        "rating_max": max((m.rating for m in movies if m.rating is not None), default=None),
        "rating_avg": round(
            sum(m.rating for m in movies if m.rating is not None)
            / max(1, sum(1 for m in movies if m.rating is not None)),
            3,
        ),
    }
