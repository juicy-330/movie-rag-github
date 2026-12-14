"""构建索引脚本。

用法：
    python scripts/build_index.py                       # 构建主库（豆瓣 Top250）
    python scripts/build_index.py --data data/movies.json --artifacts artifacts --force
    python scripts/build_index.py --augment data/movie_meta.json   # 可选：补 year/genres
    python scripts/build_index.py --kind incremental    # 构建增量库（豆瓣非榜单条目）
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import replace
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from movie_rag.config import load_settings  # noqa: E402
from movie_rag.indexer import build_index  # noqa: E402
from movie_rag.retriever import Retriever  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="构建电影知识库向量索引（主库 / 增量库）")
    parser.add_argument("--kind", choices=["main", "incremental"], default="main",
                        help="构建哪个库：main=豆瓣 Top250（默认），incremental=新片增量库")
    parser.add_argument("--data", help="电影 JSON 路径（主库默认 data/movies.json，增量库默认 data/movies_incremental.json）")
    parser.add_argument("--artifacts", help="索引产物目录（主库默认 artifacts/，增量库默认 artifacts/incremental）")
    parser.add_argument("--augment", help="可选：补充 year/genres 的 sidecar JSON（仅主库）")
    parser.add_argument("--force", action="store_true", help="已存在索引时强制重建")
    args = parser.parse_args()

    if args.kind == "incremental":
        # 增量库走 data_path/artifact_dir 的增量字段，--data/--artifacts 覆盖也要落到对应字段
        settings = replace(
            load_settings(),
            data_path=Path(args.data or PROJECT_ROOT / "data" / "movies_incremental.json"),
            incremental_data_path=Path(args.data or PROJECT_ROOT / "data" / "movies_incremental.json"),
            artifact_dir=Path(args.artifacts or PROJECT_ROOT / "artifacts" / "incremental"),
            incremental_artifact_dir=Path(args.artifacts or PROJECT_ROOT / "artifacts" / "incremental"),
        )
    else:
        settings = load_settings(data_path=args.data, artifact_dir=args.artifacts)

    started = time.perf_counter()
    bundle = build_index(settings, augment_path=args.augment, force=args.force,
                         dataset_kind=args.kind)
    cost = time.perf_counter() - started

    print("\n索引就绪：")
    print(f"  库类型      : {args.kind}")
    print(f"  条数        : {len(bundle)}")
    print(f"  向量维度    : {bundle.store.dim}")
    print(f"  模型        : {bundle.manifest.get('embed_model')}")
    print(f"  耗时        : {cost:.1f}s")
    print(f"  产物目录    : {Path(settings.artifact_dir if args.kind == 'main' else settings.incremental_artifact_dir).resolve()}")

    retriever = Retriever(bundle, default_top_k=3)
    sample = retriever.search("有什么好看的科幻电影", top_k=3)
    print("\n切分抽样（前 3 条知识块）：")
    for row in bundle.texts[:3]:
        print(f"  - {row}")
    print("\n自检查询「有什么好看的科幻电影」top3：")
    for hit in sample.hits:
        print(f"  - {hit.describe()}")
    for warning in sample.warnings:
        print(f"  ! {warning}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
