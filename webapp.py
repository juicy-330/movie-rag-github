# -*- coding: utf-8 -*-
"""movie-rag Web 层：问答 + 电影库。

只调用 movie_rag.engine 的 retrieve / ask，不改动检索与护栏逻辑，
不修改 data/movies.json。标准库实现，无第三方 Web 框架、无 CDN。

启动：
    python webapp.py --port 8010
    # 无 Key 也可启动；问答页会展示召回结果并提示生成环节未执行。

环境变量：
    DEEPSEEK_API_KEY      生成模型 Key（可选；缺失时仅检索）
    MOVIERAG_LOCAL_ONLY   默认 1，只从本地缓存加载向量模型
"""
from __future__ import annotations

import argparse
import html
import json
import os
import re
import sys
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlencode, urlparse

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("MOVIERAG_LOCAL_ONLY", "1")

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from movie_rag.engine import RagEngine  # noqa: E402
from movie_rag.generator import GenerationError, MissingAPIKeyError  # noqa: E402
from movie_rag.retriever import RetrievalResult  # noqa: E402

TEMPLATES = ROOT / "templates"
STATIC = ROOT / "static"
LOCK = threading.Lock()
ENGINE: RagEngine | None = None
# 多轮追问会话状态：web 层持有，engine 保持无状态；只保留最近 MAX_SESSION_TURNS 轮，
# 防止上下文越滚越长。会话存活于进程内存（本地演示场景，重启即清空）。
SESSIONS: dict[str, list[dict]] = {}
SESSION_LOCK = threading.Lock()
MAX_SESSION_TURNS = 6
MAX_SESSIONS = 200
# 资料快照说明（启动时生成，所有页面底部展示）：口径与诚信要求显式标注来源与快照日期
SNAPSHOT_TEXT = "资料快照：加载中"
BRAND_SUB = "豆瓣 Top250 + 新片增量"

STATIC_TYPES = {
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".svg": "image/svg+xml",
    ".ico": "image/x-icon",
}

CITE_RE = re.compile(r"\[(\d{1,2})\]")


def esc(value) -> str:
    return html.escape("" if value is None else str(value), quote=True)


def render(name: str, **ctx: str) -> str:
    text = (TEMPLATES / name).read_text(encoding="utf-8")
    ctx.setdefault("snapshot", SNAPSHOT_TEXT)
    ctx.setdefault("brand_sub", BRAND_SUB)
    for key, value in ctx.items():
        text = text.replace("{{" + key + "}}", value)
    return text


def href_for(item: dict) -> str:
    """按来源生成详情页链接：主库走 /movie/{rank}，增量库走 /movie/douban/{subject_id}。"""
    if item.get("is_top250", True) and item.get("rank"):
        return f"/movie/{int(item['rank'])}"
    sid = str(item.get("source_id") or "")
    return f"/movie/douban/{sid}" if sid else "#"


def source_badge(item: dict) -> str:
    """来源徽标：主库显示榜单名次，增量库显式标注"非Top250"。"""
    if item.get("is_top250", False):
        rank = item.get("rank")
        label = f"豆瓣Top250 第{int(rank)}名" if rank else "豆瓣Top250"
        return f'<span class="badge src">{esc(label)}</span>'
    return '<span class="badge src inc">豆瓣条目（非Top250）</span>'


def source_rows(sources: list[dict], used: list[int]) -> str:
    """渲染召回资料列表：片名可点、相似度、评分、导演、是否被引用。"""
    if not sources:
        return '<li class="empty">本次没有召回任何资料。</li>'
    used_set = {int(u) for u in used}
    rows = []
    for item in sources:
        idx = int(item.get("index", 0))
        cited = idx in used_set
        directors = "、".join(item.get("directors") or []) or "源数据无导演"
        rating = f"{item['rating']:.1f}" if item.get("rating") is not None else "源数据无评分"
        badge = '<span class="badge cited">已引用</span>' if cited else '<span class="badge">未引用</span>'
        rows.append(
            f'<li><span class="sid">[{idx}]</span>'
            f'<div class="src-main"><a href="{esc(href_for(item))}">{esc(item.get("title"))}</a> '
            f'{source_badge(item)} {badge}'
            f'<div class="src-meta">相似度 {float(item.get("similarity", 0)):.4f} · 评分 {esc(rating)} · 导演 {esc(directors)}</div>'
            f"</div></li>"
        )
    return "\n".join(rows)


def hit_to_source(hit, index: int) -> dict:
    data = hit.to_dict()
    data["index"] = index
    data["href"] = href_for(data)
    return data


# ---------- 筛选浏览（纯结构化查询：不走向量、不调用大模型） ----------
SOURCES = {"all", "main", "incremental"}
SORTS = {"rank", "rating", "year"}
DEFAULT_FILTERS = {
    "source": "all",
    "genre": "",
    "year_from": None,
    "year_to": None,
    "rating_min": None,
    "rating_max": None,
    "sort": "rank",
}


def _first(query: dict, name: str, default: str = "") -> str:
    return (query.get(name) or [default])[0].strip()


def _to_int(value: str) -> int | None:
    try:
        return int(value) if value not in ("", None) else None
    except ValueError:
        return None


def _to_float(value: str) -> float | None:
    try:
        return float(value) if value not in ("", None) else None
    except ValueError:
        return None


def parse_filters(query: dict) -> dict:
    """解析 URL 参数；非法值一律回退默认，保证页面不会因手改 URL 而 500。"""
    source = _first(query, "source", "all")
    sort = _first(query, "sort", "rank")
    year_from, year_to = _to_int(_first(query, "year_from")), _to_int(_first(query, "year_to"))
    rating_min, rating_max = _to_float(_first(query, "rating_min")), _to_float(_first(query, "rating_max"))
    if year_from is not None and year_to is not None and year_from > year_to:
        year_from, year_to = year_to, year_from
    if rating_min is not None and rating_max is not None and rating_min > rating_max:
        rating_min, rating_max = rating_max, rating_min
    return {
        "source": source if source in SOURCES else "all",
        "genre": _first(query, "genre"),
        "year_from": year_from,
        "year_to": year_to,
        "rating_min": rating_min,
        "rating_max": rating_max,
        "sort": sort if sort in SORTS else "rank",
    }


def filters_to_qs(filters: dict, **overrides) -> str:
    """把筛选状态拼回查询串，用于 tab/chip/排序链接；空值不写入 URL。"""
    merged = {**filters, **overrides}
    params = []
    for key in ("source", "genre", "year_from", "year_to", "rating_min", "rating_max", "sort"):
        value = merged.get(key)
        if value in (None, "", 0) and key not in {"source", "sort"}:
            continue
        if key == "source" and value == "all":
            continue
        if key == "sort" and value == "rank":
            continue
        params.append((key, value))
    return ("?" + urlencode(params)) if params else ""


def select_movies(filters: dict) -> tuple[list, dict]:
    """按来源/类型/年份/评分筛选并排序，返回 (条目, 统计)。

    评分口径：rating 为 None（未上映/暂无评分）的条目不会被当作 0 分，
    在启用任何评分区间时一律排除，并单独计数，页面显式说明。
    """
    if filters["source"] == "main":
        pool = [(m, "main") for m in ENGINE.movies]
    elif filters["source"] == "incremental":
        pool = [(m, "incremental") for m in ENGINE.incremental_movies]
    else:
        pool = [(m, "main") for m in ENGINE.movies]
        pool += [(m, "incremental") for m in ENGINE.incremental_movies]

    total = len(pool)
    genre = filters["genre"]
    year_from, year_to = filters["year_from"], filters["year_to"]
    rating_min, rating_max = filters["rating_min"], filters["rating_max"]
    rating_filter_on = rating_min is not None or rating_max is not None

    kept: list[tuple] = []
    no_rating_dropped = 0
    no_year_dropped = 0
    for movie, lib in pool:
        if genre and not any(genre == g or genre in g or g in genre for g in movie.genres):
            continue
        if year_from is not None or year_to is not None:
            if movie.year is None:
                no_year_dropped += 1
                continue
            if year_from is not None and movie.year < year_from:
                continue
            if year_to is not None and movie.year > year_to:
                continue
        if rating_filter_on:
            if movie.rating is None:
                no_rating_dropped += 1
                continue
            if rating_min is not None and movie.rating < rating_min:
                continue
            if rating_max is not None and movie.rating > rating_max:
                continue
        kept.append((movie, lib))

    sort = filters["sort"]
    if sort == "rating":
        kept.sort(key=lambda ml: (ml[0].rating if ml[0].rating is not None else -1.0, -ml[0].rank), reverse=True)
    elif sort == "year":
        kept.sort(key=lambda ml: (ml[0].year if ml[0].year is not None else -1, ml[0].rating or 0), reverse=True)
    else:
        # 排名排序：只有 Top250 有排名，增量库一律排在榜单之后，绝不混进排名序列
        kept.sort(key=lambda ml: (
            0 if ml[0].is_top250 else 1,
            ml[0].rank if ml[0].is_top250 else 0,
            -(ml[0].rating if ml[0].rating is not None else -1.0),
        ))

    main_count = sum(1 for _, lib in kept if lib == "main")
    return kept, {
        "total": total,
        "main_count": main_count,
        "inc_count": len(kept) - main_count,
        "no_rating_dropped": no_rating_dropped,
        "no_year_dropped": no_year_dropped,
    }


def similar_movies(movie, top_k: int = 5) -> list[dict]:
    """跨双库向量最近邻（复用离线 embeddings + FAISS，不调用任何大模型）。

    - 取该片在本库索引中的原始向量（IndexFlatIP.reconstruct，不重新编码）；
    - 分别检索主库与增量库，按 movie_id 去重并排除影片自身；
    - 两个库的 ID 映射各自独立（行号只在本 bundle 内有效），不交叉使用。
    """
    src_bundle = ENGINE.bundle if movie.is_top250 else ENGINE.incremental_bundle
    if src_bundle is None:
        return []
    position = next((i for i, m in enumerate(src_bundle.movies) if m.movie_id == movie.movie_id), None)
    if position is None:
        return []
    vector = src_bundle.store.vector(position)

    candidates: dict[str, tuple[float, str, object]] = {}
    for lib, bundle in (("main", ENGINE.bundle), ("incremental", ENGINE.incremental_bundle)):
        if bundle is None or bundle.store.size == 0:
            continue
        scores, positions = bundle.store.search(vector, min(bundle.store.size, top_k * 4))
        for score, pos in zip(scores, positions):
            if pos < 0:
                continue
            cand = bundle.movies[int(pos)]
            if cand.movie_id == movie.movie_id:
                continue  # 排除影片自身
            prev = candidates.get(cand.movie_id)
            if prev is None or float(score) > prev[0]:
                candidates[cand.movie_id] = (float(score), lib, cand)

    ordered = sorted(candidates.values(), key=lambda t: t[0], reverse=True)[:top_k]
    return [
        {
            "title": cand.title,
            "year": cand.year,
            "rating": cand.rating,
            "genres": list(cand.genres),
            "is_top250": cand.is_top250,
            "rank": cand.rank if cand.is_top250 else None,
            "href": href_for(cand.to_source()),
            "similarity": round(score, 4),
        }
        for score, _lib, cand in ordered
    ]


def render_similar(movie) -> str:
    items = similar_movies(movie)
    if not items:
        return (
            '<h2>看过这部，还想看什么</h2>'
            '<p class="note">索引中暂无可比对的相似影片。</p>'
        )
    rows = []
    for item in items:
        rating = f"{item['rating']:.1f}" if item["rating"] is not None else "暂无评分"
        year = str(item["year"]) if item["year"] is not None else "年份未知"
        genres = "、".join(item["genres"]) or "类型未知"
        badge = source_badge(item)
        rows.append(
            f'<li><a href="{esc(item["href"])}">{esc(item["title"])}</a> {badge}'
            f'<div class="src-meta">相似度 {item["similarity"]:.4f} · {esc(year)} · '
            f'评分 {esc(rating)} · {esc(genres)}</div></li>'
        )
    return (
        '<h2>看过这部，还想看什么</h2>'
        '<p class="note">以下 5 部为 bge 向量余弦相似度最近邻（复用离线索引，'
        "不调用大模型、非人工推荐），可跨主库与增量库。</p>"
        f'<ol class="similar">{"".join(rows)}</ol>'
    )


class Handler(BaseHTTPRequestHandler):
    server_version = "movie-rag-web/1.0"

    # ---------- 基础输出 ----------
    def send_html(self, body: str, status: int = 200) -> None:
        data = body.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def send_json(self, payload: dict, status: int = 200) -> None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def send_static(self, path: Path) -> None:
        if not path.exists() or not path.is_file():
            self.send_json({"error": "not found"}, 404)
            return
        data = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", STATIC_TYPES.get(path.suffix, "application/octet-stream"))
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, fmt: str, *args) -> None:
        sys.stderr.write("%s %s\n" % (self.address_string(), fmt % args))

    # ---------- 路由 ----------
    def do_GET(self) -> None:
        url = urlparse(self.path)
        try:
            if url.path == "/":
                self.send_html(render("index.html"))
            elif url.path == "/movies":
                self.page_movies(url)
            elif url.path.startswith("/movie/douban/"):
                self.page_movie_incremental(url)
            elif url.path.startswith("/movie/"):
                self.page_movie(url)
            elif url.path.startswith("/static/"):
                rel = url.path[len("/static/"):]
                target = (STATIC / rel).resolve()
                if STATIC.resolve() not in target.parents:
                    self.send_json({"error": "forbidden"}, 403)
                    return
                self.send_static(target)
            elif url.path == "/api/movies":
                self.api_movies(url)
            elif url.path == "/api/similar":
                self.api_similar(url)
            elif url.path == "/health":
                inc = ENGINE.incremental_bundle
                self.send_json({
                    "ok": True,
                    "rows": len(ENGINE.movies),
                    "incremental_rows": len(inc.movies) if inc else 0,
                    "incremental_available": inc is not None,
                })
            else:
                self.send_html(render("404.html"), 404)
        except Exception as exc:  # 页面级兜底：不让浏览器看到裸栈
            self.send_html(f"<h1>500</h1><p>{esc(type(exc).__name__)}: {esc(exc)}</p>", 500)

    def do_POST(self) -> None:
        if urlparse(self.path).path != "/api/ask":
            self.send_json({"error": "not found"}, 404)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length).decode("utf-8") if length else "{}"
            body = json.loads(raw or "{}")
            question = str(body.get("question", "")).strip()
            session_id = str(body.get("session_id") or "").strip()[:64]
        except (ValueError, json.JSONDecodeError):
            self.send_json({"error": "请求体必须是 JSON，且包含 question"}, 400)
            return
        if not question:
            self.send_json({"error": "问题不能为空"}, 400)
            return
        if len(question) > 500:
            self.send_json({"error": "问题过长（上限 500 字）"}, 400)
            return
        self.api_ask(question, session_id)

    # ---------- 页面 ----------
    def page_movies(self, url) -> None:
        query = parse_qs(url.query)
        filters = parse_filters(query)
        kept, stats = select_movies(filters)

        main_total = len(ENGINE.movies)
        inc_total = len(ENGINE.incremental_movies)
        tabs = [
            f'<a class="tab{" on" if filters["source"] == "all" else ""}" '
            f'href="/movies{filters_to_qs(filters, source="all")}">全部（{main_total + inc_total}）</a>',
            f'<a class="tab{" on" if filters["source"] == "main" else ""}" '
            f'href="/movies{filters_to_qs(filters, source="main")}">豆瓣 Top250（{main_total}）</a>',
            f'<a class="tab{" on" if filters["source"] == "incremental" else ""}" '
            f'href="/movies{filters_to_qs(filters, source="incremental")}">新片增量（{inc_total}）</a>',
        ]

        pool = (
            ENGINE.movies if filters["source"] == "main"
            else ENGINE.incremental_movies if filters["source"] == "incremental"
            else list(ENGINE.movies) + list(ENGINE.incremental_movies)
        )
        all_genres = sorted({g for m in pool for g in m.genres})
        chips = [
            f'<a class="chip{" on" if not filters["genre"] else ""}" '
            f'href="/movies{filters_to_qs(filters, genre="")}">全部类型</a>'
        ]
        for g in all_genres:
            count = sum(1 for m in pool if g in m.genres or any(g in x for x in m.genres))
            on = " on" if g == filters["genre"] else ""
            chips.append(
                f'<a class="chip{on}" href="/movies{filters_to_qs(filters, genre=g)}">{esc(g)} {count}</a>'
            )

        sort_links = []
        for key, label in (("rank", "按排名"), ("rating", "按评分"), ("year", "按年份")):
            on = " on" if filters["sort"] == key else ""
            sort_links.append(
                f'<a class="chip{on}" href="/movies{filters_to_qs(filters, sort=key)}">{label}</a>'
            )

        # 年份/评分输入框保持用户已填的值（非法值已回退，故用规范化后的值）
        def val(key: str) -> str:
            value = filters.get(key)
            return "" if value is None else str(value)

        rows = []
        for movie, lib in kept:
            genres = "、".join(movie.genres) if movie.genres else '<span class="muted">源数据无类型</span>'
            directors = "、".join(movie.directors) if movie.directors else "源数据无导演"
            rating = f"{movie.rating:.1f}" if movie.rating is not None else '<span class="muted">暂无评分</span>'
            year = str(movie.year) if movie.year is not None else '<span class="muted">—</span>'
            if lib == "main":
                rank_cell = f"{movie.rank}"
                href = f"/movie/{movie.rank}"
            else:
                rank_cell = '<span class="muted">—</span>'
                href = f"/movie/douban/{esc(movie.source_id)}"
            badge = source_badge({"is_top250": lib == "main", "rank": movie.rank})
            rows.append(
                f'<tr><td>{badge}</td><td class="num">{rank_cell}</td>'
                f'<td><a href="{href}">{esc(movie.title)}</a></td>'
                f'<td class="num">{rating}</td>'
                f'<td class="num">{year}</td><td>{genres}</td><td>{esc(directors)}</td></tr>'
            )

        conds = []
        if filters["genre"]:
            conds.append(f"类型={filters['genre']}")
        if filters["year_from"] is not None or filters["year_to"] is not None:
            conds.append(f"年份 {filters['year_from'] or '不限'}–{filters['year_to'] or '不限'}")
        if filters["rating_min"] is not None or filters["rating_max"] is not None:
            conds.append(f"评分 {filters['rating_min'] if filters['rating_min'] is not None else '不限'}"
                         f"–{filters['rating_max'] if filters['rating_max'] is not None else '不限'}")
        heading = "、".join(conds) if conds else "全部影片"

        notes = []
        if stats["inc_count"] and filters["source"] != "incremental":
            notes.append("增量库条目（非 Top250）不参与榜单排名，统一排在榜单之后")
        if stats["no_rating_dropped"]:
            notes.append(f"另有 {stats['no_rating_dropped']} 条因「暂无评分」被评分区间排除（不按 0 分处理）")
        if stats["no_year_dropped"]:
            notes.append(f"另有 {stats['no_year_dropped']} 条因缺年份被年份区间排除")
        if not rows:
            notes.append("没有符合当前筛选条件的影片，可放宽条件或点「全部类型」重置")
        note = "；".join(notes) or "可按类型、年份、评分筛选，并按排名/评分/年份排序。"

        count_line = (
            f"命中 {len(kept)} 条 / 共 {stats['total']} 条"
            f"（Top250 {stats['main_count']} 条，增量 {stats['inc_count']} 条）"
        )

        self.send_html(render(
            "movies.html",
            tabs="\n".join(tabs),
            chips="\n".join(chips),
            sort_links="\n".join(sort_links),
            rows="\n".join(rows),
            count=str(len(kept)),
            total=str(stats["total"]),
            note=esc(note),
            count_line=esc(count_line),
            heading=esc(heading),
            val_year_from=esc(val("year_from")),
            val_year_to=esc(val("year_to")),
            val_rating_min=esc(val("rating_min")),
            val_rating_max=esc(val("rating_max")),
            hidden_source=f'<input type="hidden" name="source" value="{esc(filters["source"])}">',
            hidden_sort=f'<input type="hidden" name="sort" value="{esc(filters["sort"])}">',
            reset_href=esc("/movies" + filters_to_qs(filters, genre="", year_from=None,
                                                      year_to=None, rating_min=None, rating_max=None)),
        ))

    def page_movie(self, url) -> None:
        raw = url.path[len("/movie/"):].strip("/")
        if not raw.isdigit():
            self.send_html(render("404.html"), 404)
            return
        rank = int(raw)
        movie = next((m for m in ENGINE.movies if m.rank == rank), None)
        if movie is None:
            self.send_html(render("404.html"), 404)
            return
        genres = "、".join(movie.genres) if movie.genres else "源数据无类型"
        directors = "、".join(movie.directors) if movie.directors else "源数据无导演"
        year = str(movie.year) if movie.year is not None else "源数据无年份"
        rating = f"{movie.rating:.1f}" if movie.rating is not None else "源数据无评分"
        count = f"{movie.rating_count:,} 人评价" if movie.rating_count is not None else "源数据无评价人数"
        if movie.summary:
            summary = f'<p class="summary">{esc(movie.summary)}</p>'
        else:
            summary = (
                '<p class="summary missing">源数据无短评。'
                "该片在豆瓣 Top250 列表页没有短评字段，页面不补写任何内容。</p>"
            )
        self.send_html(render(
            "movie.html",
            title=esc(movie.title),
            rank_line=esc(f"豆瓣 Top250 第 {movie.rank} 名 · {count}"),
            rating=esc(rating),
            directors=esc(directors),
            genres=esc(genres),
            year=esc(year),
            rank_fact=esc(f"第 {movie.rank} 名（豆瓣 Top250）"),
            source_note="",
            summary_heading="豆瓣短评",
            summary=summary,
            similar=render_similar(movie),
            url=esc(movie.url),
        ))

    def page_movie_incremental(self, url) -> None:
        mid = url.path[len("/movie/douban/"):].strip("/")
        if not mid.isdigit():
            self.send_html(render("404.html"), 404)
            return
        movie = next(
            (m for m in ENGINE.incremental_movies if m.movie_id == mid or m.source_id == mid),
            None,
        )
        if movie is None:
            self.send_html(render("404.html"), 404)
            return
        genres = "、".join(movie.genres) if movie.genres else "源数据无类型"
        directors = "、".join(movie.directors) if movie.directors else "源数据无导演"
        year = str(movie.year) if movie.year is not None else "源数据无年份"
        rating = f"{movie.rating:.1f}" if movie.rating is not None else "暂无豆瓣评分"
        count = f"{movie.rating_count:,} 人评价" if movie.rating_count is not None else "源数据无评价人数"
        if movie.summary:
            summary = f'<p class="summary">{esc(movie.summary)}</p>'
        else:
            summary = (
                '<p class="summary missing">该条目暂无简介。'
                "增量库不补写、不推测任何资料缺失的字段。</p>"
            )
        note = (
            '<p class="note">该条目来自新片增量库（豆瓣条目，非 Top250），'
            "不参与榜单排名；评分口径仍为豆瓣，快照日期见页面底部。</p>"
        )
        self.send_html(render(
            "movie.html",
            title=esc(movie.title),
            rank_line=esc(f"豆瓣条目（非Top250，无榜单排名） · {rating} · {count}"),
            rating=esc(rating),
            directors=esc(directors),
            genres=esc(genres),
            year=esc(year),
            rank_fact="不在豆瓣 Top250，无榜单排名",
            source_note=note,
            summary_heading="豆瓣简介",
            summary=summary,
            similar=render_similar(movie),
            url=esc(movie.url),
        ))

    def api_movies(self, url) -> None:
        filters = parse_filters(parse_qs(url.query))
        kept, stats = select_movies(filters)
        self.send_json({
            "count": len(kept),
            "filters": filters,
            "stats": stats,
            "items": [
                {**movie.to_source(), "library": lib}
                for movie, lib in kept
            ],
        })

    def api_similar(self, url) -> None:
        query = parse_qs(url.query)
        movie_id = _first(query, "movie_id")
        source = _first(query, "source", "")
        if not movie_id:
            self.send_json({"error": "缺少 movie_id 参数"}, 400)
            return
        pools = []
        if source in ("", "main"):
            pools.extend((m, "main") for m in ENGINE.movies)
        if source in ("", "incremental"):
            pools.extend((m, "incremental") for m in ENGINE.incremental_movies)
        movie = next((m for m, _lib in pools if m.movie_id == movie_id or m.source_id == movie_id), None)
        if movie is None:
            self.send_json({"error": f"未找到影片：{movie_id}"}, 404)
            return
        self.send_json({
            "movie": movie.to_source(),
            "metric": "cosine_similarity（bge-small-zh-v1.5 文档向量，IndexFlatIP）",
            "items": similar_movies(movie),
        })

    # ---------- 问答 ----------
    def api_ask(self, question: str, session_id: str = "") -> None:
        with SESSION_LOCK:
            history = list(SESSIONS.get(session_id, [])) if session_id else []
        with LOCK:
            try:
                payload = ENGINE.ask(question, history=history or None)
                for item in payload.get("sources", []):
                    item.setdefault("href", href_for(item))
                self._remember_turn(session_id, question, payload)
                self.send_json(payload)
                return
            except MissingAPIKeyError as exc:
                result = ENGINE.retrieve(question)
                payload = self._retrieval_only(question, result)
                payload.update(
                    no_key=True,
                    generated=False,
                    reason=str(exc),
                    warnings=payload["warnings"] + [
                        "[config] 未配置 DEEPSEEK_API_KEY，已跳过生成环节，仅展示召回资料。"
                    ],
                )
                self.send_json(payload)
                return
            except GenerationError as exc:
                try:
                    result = ENGINE.retrieve(question)
                    payload = self._retrieval_only(question, result)
                except Exception:
                    payload = {"query": question, "sources": [], "used_sources": [], "warnings": []}
                payload.update(
                    generated=False,
                    error=f"生成接口调用失败：{exc}",
                    warnings=payload["warnings"] + [
                        "[generate] 生成环节失败，以下仅为检索结果，未生成答案。"
                    ],
                )
                self.send_json(payload, 502)
                return
            except Exception as exc:
                self.send_json({
                    "query": question,
                    "error": f"服务端异常：{type(exc).__name__}",
                    "sources": [],
                    "used_sources": [],
                    "warnings": [],
                }, 500)

    def _remember_turn(self, session_id: str, question: str, payload: dict) -> None:
        """把本轮问答存入会话历史（反问轮也存，用户回答反问时可供改写参考）；
        失败轮（error）不存。会话数与轮数都有上限。"""
        if not session_id or payload.get("error"):
            return
        with SESSION_LOCK:
            sessions = SESSIONS
            if session_id not in sessions and len(sessions) >= MAX_SESSIONS:
                oldest = next(iter(sessions))
                sessions.pop(oldest, None)
            sess = sessions.setdefault(session_id, [])
            history_used = len(sess)  # 本轮存入前已有的轮数，即本次改写实际可用的上文
            sess.append({"q": question, "a": str(payload.get("answer") or "")})
            del sess[:-MAX_SESSION_TURNS]
        payload.setdefault("session", {})
        payload["session"] = {
            "id": session_id,
            "turns": history_used + 1,
            "history_used": history_used,
        }

    @staticmethod
    def _retrieval_only(question: str, result: RetrievalResult) -> dict:
        sources = [hit_to_source(h, i) for i, h in enumerate(result.hits, start=1)]
        return {
            "query": question,
            "answer": "",
            "used_sources": [],
            "refused": False,
            "reason": "",
            "sources": sources,
            "generated": False,
            "format_ok": False,
            "structured": False,
            "format_source": "",
            "attempts": 0,
            "citation_valid": True,
            "uncited_claims": [],
            "model": ENGINE.settings.chat_model,
            "retrieval": {
                "top_k": len(result.hits),
                "scanned": result.scanned,
                "min_similarity": 0.0,
                "applied_filters": result.applied_filters,
                "ignored_filters": result.ignored_filters,
                "hits": [
                    {"title": h.movie.title, "similarity": round(h.score, 4)}
                    for h in result.hits
                ],
            },
            "warnings": [f"[retrieval] {w}" for w in result.warnings],
        }


def _build_snapshot_text() -> None:
    """启动时生成快照说明：主库/增量库的快照日期 + 口径声明，页面底部展示。"""
    global SNAPSHOT_TEXT
    main_at = str(ENGINE.bundle.manifest.get("built_at") or "")[:10]
    inc = ENGINE.incremental_bundle
    if inc is not None:
        inc_at = str(inc.manifest.get("snapshot_at") or inc.manifest.get("built_at") or "")[:10]
        inc_part = f" · 增量库 {inc_at}（{len(inc.movies)} 条）" if inc_at else f" · 增量库 {len(inc.movies)} 条"
    else:
        inc_part = " · 增量库未加载"
    SNAPSHOT_TEXT = (
        f"资料快照：主库 {main_at or '未知'}{inc_part}；"
        "评分与排名以豆瓣为准，增量条目无榜单排名；仅本地课程演示，非实时数据"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="movie-rag 网页服务（问答 + 电影库）")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8010)
    args = parser.parse_args()

    global ENGINE
    print("[web] 加载索引与向量模型……", flush=True)
    ENGINE = RagEngine()
    _build_snapshot_text()
    inc = ENGINE.incremental_bundle
    count = len(ENGINE.movies)
    print(f"[web] 就绪：主库 {count} 条；增量库 {len(inc.movies) if inc else 0} 条"
          f"（{'已加载' if inc else '未加载，已降级为主库'}）；模型 {ENGINE.settings.embed_model}", flush=True)
    print(f"[web] {SNAPSHOT_TEXT}", flush=True)
    print(f"[web] 生成模型：{ENGINE.settings.chat_model}；"
          f"API Key：{'已配置' if ENGINE.settings.has_api_key else '未配置（仅检索模式）'}", flush=True)
    print(f"[web] http://{args.host}:{args.port}/", flush=True)

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[web] 已停止")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
