"""命令行交互 demo。

用法：
    python demo_cli.py                      # 交互模式，直接输入问题
    python demo_cli.py -q "有什么好看的科幻电影"
    python demo_cli.py -q "泰坦尼克号的导演是谁" -q "评分9.0以上有哪些" --top-k 5
    python demo_cli.py -q "科幻电影" --retrieve-only          # 只跑检索，不调用大模型
    python demo_cli.py -q "科幻电影" --filter min_rating=9.3  # 元数据过滤（可重复）
    python demo_cli.py -q "问题" --show-prompt                # 打印组装好的 prompt
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from movie_rag.config import load_settings  # noqa: E402
from movie_rag.engine import RagEngine  # noqa: E402
from movie_rag.generator import GenerationError  # noqa: E402
from movie_rag.indexer import build_index, index_exists  # noqa: E402
from movie_rag.prompt import describe_prompt  # noqa: E402
from movie_rag.retriever import RetrievalResult  # noqa: E402


def parse_filters(pairs: list[str] | None) -> dict:
    filters: dict = {}
    for pair in pairs or []:
        if "=" not in pair:
            raise SystemExit(f"过滤条件格式应为 key=value，收到：{pair}")
        key, value = pair.split("=", 1)
        key, value = key.strip(), value.strip()
        if key == "genres":
            filters.setdefault("genres", []).append(value)
        elif key in {"min_rating", "max_rating"}:
            filters[key] = float(value)
        elif key == "rank_max":
            filters[key] = int(value)
        elif key == "year_range":
            start, end = value.split("-")
            filters[key] = (int(start), int(end))
        else:
            raise SystemExit(f"不支持的过滤字段：{key}")
    return filters


def print_retrieval(result: RetrievalResult) -> None:
    print(
        f"\n【召回】{result.query}  扫描 {result.scanned} 条，命中 {len(result.hits)} 条"
        f"，生效过滤：{result.applied_filters or '无'}"
    )
    for i, hit in enumerate(result.hits, start=1):
        movie = hit.movie
        parts = [f"第 {movie.rank} 名", f"评分 {movie.rating}" if movie.rating else "评分缺失"]
        if movie.directors:
            parts.append("导演 " + "/".join(movie.directors))
        if movie.year:
            parts.append(f"{movie.year}年")
        if movie.genres:
            parts.append("类型 " + "/".join(movie.genres))
        print(f"  [{i}] {movie.title}  sim={hit.score:.4f}  ({'，'.join(parts)})")
        if movie.summary:
            print(f"       └ {movie.summary}")
    for warning in result.warnings:
        print(f"  ! {warning}")


def print_answer(payload: dict) -> None:
    print("\n【回答】")
    print(payload["answer"] or "（空）")
    if payload["generated"]:
        print(
            f"\n（模型 {payload['model']}，来源 {len(payload['sources'])} 条，"
            f"format_ok={payload['format_ok']}，attempts={payload['attempts']}，"
            f"citation_valid={payload['citation_valid']}，"
            f"未引用主张 {len(payload['uncited_claims'])} 条）"
        )
    if payload.get("refused"):
        print(f"（refused=true：{payload.get('reason') or '资料不足'}）")
    for warning in payload["warnings"]:
        print(f"  ! {warning}")


def print_payload_sources(payload: dict) -> None:
    retrieval = payload["retrieval"]
    print(
        f"\n【召回】{payload['query']}  命中 {retrieval['top_k']} 条"
        f"（扫描 {retrieval['scanned']} 条），生效过滤：{retrieval['applied_filters'] or '无'}"
    )
    for source in payload["sources"]:
        print(
            f"  [{source['index']}] {source['title']}  sim={source['similarity']:.4f}  "
            f"(评分 {source['rating']}，第 {source['rank']} 名)"
        )
        if source["summary"]:
            print(f"       └ {source['summary']}")
    for key in retrieval["ignored_filters"]:
        print(f"  ! 过滤条件 {key} 在数据中无对应字段，未生效")


def answer_one(engine: RagEngine, args: argparse.Namespace, question: str) -> None:
    print("\n" + "=" * 78)
    print(f"问题：{question}")
    print("=" * 78)
    filters = parse_filters(args.filter)

    try:
        if args.retrieve_only or not engine.settings.has_api_key:
            result = engine.retrieve(
                question,
                top_k=args.top_k,
                filters=filters,
                sort_by=args.sort_by,
                min_similarity=args.min_similarity,
            )
            print_retrieval(result)
            if not args.retrieve_only:
                print("\n【生成环节未执行】未检测到 DEEPSEEK_API_KEY，检索链路已跑通，回答需配置 Key 后生成。")
            if args.show_prompt:
                _, messages = engine.prepare(
                    question,
                    top_k=args.top_k,
                    filters=filters,
                    sort_by=args.sort_by,
                    min_similarity=args.min_similarity,
                )
                print("\n【prompt 结构】")
                print(describe_prompt(messages))
                print("\n【user 消息】")
                print(messages[-1]["content"])
            return

        payload = engine.ask(
            question,
            top_k=args.top_k,
            filters=filters,
            sort_by=args.sort_by,
            min_similarity=args.min_similarity,
        )
        print_payload_sources(payload)
        print_answer(payload)
        if args.show_prompt:
            _, messages = engine.prepare(
                question,
                top_k=args.top_k,
                filters=filters,
                sort_by=args.sort_by,
                min_similarity=args.min_similarity,
            )
            print("\n【prompt 结构】")
            print(describe_prompt(messages))
    except GenerationError as exc:
        print(f"\n【生成失败】{exc}")


def main() -> int:
    parser = argparse.ArgumentParser(description="电影知识问答 RAG 命令行 demo")
    parser.add_argument("-q", "--query", action="append", help="问题，可重复传入多个")
    parser.add_argument("--top-k", type=int, default=None, help="召回条数，默认取配置值")
    parser.add_argument("--filter", action="append", help="过滤条件，如 min_rating=9.0 / rank_max=50")
    parser.add_argument(
        "--sort-by",
        default="relevance",
        choices=["relevance", "rating"],
        help="排序方式：relevance=语义相关度，rating=按评分",
    )
    parser.add_argument("--retrieve-only", action="store_true", help="只检索，不调用大模型")
    parser.add_argument(
        "--min-similarity",
        type=float,
        default=0.0,
        help="相似度门槛，低于该值的召回被丢弃（默认 0 表示不设限，建议 0.35 兜住域外问题）",
    )
    parser.add_argument("--show-prompt", action="store_true", help="打印 prompt 结构与 user 消息")
    parser.add_argument("--data", help="电影 JSON 路径")
    parser.add_argument("--artifacts", help="索引产物目录")
    parser.add_argument("--build", action="store_true", help="索引不存在时自动构建")
    args = parser.parse_args()

    settings = load_settings(data_path=args.data, artifact_dir=args.artifacts)
    if not index_exists(settings.artifact_dir):
        if args.build:
            print("未找到索引，先构建……")
            build_index(settings)
        else:
            print(f"未找到索引：{settings.artifact_dir}\n请先运行：python scripts/build_index.py")
            return 1

    engine = RagEngine(settings)
    print(f"索引：{Path(settings.artifact_dir).resolve()}（{len(engine.movies)} 条电影）")
    if not settings.has_api_key and not args.retrieve_only:
        print("提示：未检测到 DEEPSEEK_API_KEY，生成环节将跳过，仅展示召回结果。")

    for question in args.query or []:
        answer_one(engine, args, question)

    if args.query:
        return 0

    print("\n交互模式：输入问题回车即可，exit / quit 退出。")
    while True:
        try:
            question = input("\n❯ ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n已退出。")
            return 0
        if not question:
            continue
        if question.lower() in {"exit", "quit", "q"}:
            print("已退出。")
            return 0
        answer_one(engine, args, question)


if __name__ == "__main__":
    raise SystemExit(main())
