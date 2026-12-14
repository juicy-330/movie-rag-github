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
from urllib.parse import parse_qs, urlparse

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
        chosen = (query.get("genre") or [""])[0].strip()
        source = (query.get("source") or ["top250"])[0].strip()
        incremental = source == "incremental"
        movies = ENGINE.incremental_movies if incremental else ENGINE.movies
        total = len(movies)

        # 来源切换 tab：Top250 主库 / 新片增量库，两库分开展示，不混排
        main_count = len(ENGINE.movies)
        inc_count = len(ENGINE.incremental_movies)
        tabs = [
            f'<a class="tab{" on" if not incremental else ""}" href="/movies">豆瓣 Top250（{main_count}）</a>',
            f'<a class="tab{" on" if incremental else ""}" href="/movies?source=incremental">新片增量（{inc_count}）</a>',
        ]

        all_genres = sorted({g for m in movies for g in m.genres})
        with_genres = sum(1 for m in movies if m.genres)
        filtered = [m for m in movies if chosen and chosen in m.genres] if chosen else movies

        chips = [f'<a class="chip{" on" if not chosen else ""}" href="/movies{"" if not incremental else "?source=incremental"}">全部 {len(filtered) if chosen else len(movies)}</a>']
        for g in all_genres:
            count = sum(1 for m in movies if g in m.genres)
            on = " on" if g == chosen else ""
            inc_q = "" if not incremental else "&source=incremental"
            chips.append(f'<a class="chip{on}" href="/movies?genre={esc(g)}{inc_q}">{esc(g)} {count}</a>')

        rows = []
        for m in filtered:
            genres = "、".join(m.genres) if m.genres else '<span class="muted">源数据无类型</span>'
            directors = "、".join(m.directors) if m.directors else "源数据无导演"
            rating = f"{m.rating:.1f}" if m.rating is not None else "—"
            if incremental:
                rank_cell = '<span class="muted">—</span>'
                href = f"/movie/douban/{esc(m.source_id)}"
            else:
                rank_cell = f"{m.rank}"
                href = f"/movie/{m.rank}"
            rows.append(
                f'<tr><td class="num">{rank_cell}</td>'
                f'<td><a href="{href}">{esc(m.title)}</a></td>'
                f'<td class="num">{rating}</td>'
                f'<td>{esc(directors)}</td><td>{genres}</td></tr>'
            )

        if incremental:
            heading = f"新片增量（类型：{chosen}）" if chosen else "新片增量库"
            note = (
                f"增量库为人工种子快照（非实时全量），条目均为豆瓣非榜单影片，不参与 Top250 排名；"
                f"类型字段覆盖 {with_genres}/{len(movies)} 条，其余缺类型，选择任一类型筛选时都不会出现。"
            )
            count_line = f"当前显示 {len(filtered)} / {total} 条，按年份倒序排序。"
        else:
            heading = f"类型：{chosen}" if chosen else "全部影片"
            note = (
                f"类型字段只覆盖 {with_genres}/{len(movies)} 条（{with_genres / len(movies) * 100:.1f}%）。"
                f"其余 {len(movies) - with_genres} 条源数据缺类型，选择任一类型筛选时都不会出现；"
                "这不是页面过滤遗漏。"
            )
            count_line = f"当前显示 {len(filtered)} / {total} 条，按排名排序。"

        self.send_html(render(
            "movies.html",
            tabs="\n".join(tabs),
            chips="\n".join(chips),
            rows="\n".join(rows),
            count=str(len(filtered)),
            total=str(total),
            note=esc(note),
            count_line=esc(count_line),
            heading=esc(heading),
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
            url=esc(movie.url),
        ))

    def api_movies(self, url) -> None:
        query = parse_qs(url.query)
        genre = (query.get("genre") or [""])[0].strip()
        source = (query.get("source") or ["top250"])[0].strip()
        movies = ENGINE.incremental_movies if source == "incremental" else ENGINE.movies
        if genre:
            movies = [m for m in movies if genre in m.genres]
        self.send_json({
            "count": len(movies),
            "genre": genre,
            "source": source,
            "items": [m.to_source() for m in movies],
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
