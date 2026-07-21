"""行为多随机种子共识聚类命令行入口。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .consensus import build_behavior_consensus


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """解析参数；允许显式 ``argv``，便于单元测试和流水线内调用。"""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map-root", type=Path, action="append", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cluster-count", type=int)
    parser.add_argument("--embedding-seed", type=int, default=0)
    parser.add_argument("--embedding-neighbors", type=int, default=199)
    parser.add_argument("--embedding-min-dist", type=float, default=0.051)
    parser.add_argument("--maximum-modules", type=int, default=5000)
    parser.add_argument("--minimum-mean-member-ari", type=float, default=0.5)
    parser.add_argument("--minimum-leave-one-out-ari", type=float, default=0.9)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """生成共识结果；质量门禁失败返回2，同时保留诊断JSON和图片。"""

    args = parse_args(argv)
    report = build_behavior_consensus(
        map_roots=args.map_root,
        output_dir=args.output_dir,
        cluster_count=args.cluster_count,
        embedding_seed=args.embedding_seed,
        embedding_neighbors=args.embedding_neighbors,
        embedding_min_dist=args.embedding_min_dist,
        maximum_modules=args.maximum_modules,
        minimum_mean_member_ari=args.minimum_mean_member_ari,
        minimum_leave_one_out_ari=args.minimum_leave_one_out_ari,
    )
    print(json.dumps(report, ensure_ascii=False), flush=True)
    return 0 if report["quality_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
