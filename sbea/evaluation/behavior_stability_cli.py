"""比较两次行为切分/聚类的置换不变稳定性命令。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .behavior_stability import compare_behavior_clusterings


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """解析稳定性门禁参数。"""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--left-clusters", type=Path, required=True)
    parser.add_argument("--right-clusters", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--left-name", default="run_a")
    parser.add_argument("--right-name", default="run_b")
    parser.add_argument("--boundary-tolerance-frames", type=int, default=3)
    parser.add_argument("--minimum-adjusted-rand-index", type=float, default=0.8)
    parser.add_argument("--minimum-module-boundary-f1", type=float, default=0.9)
    parser.add_argument("--minimum-transition-boundary-f1", type=float, default=0.8)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """写CSV/JSON/图片；任一稳定性门禁失败时返回2。"""

    args = parse_args(argv)
    report = compare_behavior_clusterings(
        left_clusters=args.left_clusters,
        right_clusters=args.right_clusters,
        output_dir=args.output_dir,
        left_name=args.left_name,
        right_name=args.right_name,
        boundary_tolerance_frames=args.boundary_tolerance_frames,
        minimum_adjusted_rand_index=args.minimum_adjusted_rand_index,
        minimum_module_boundary_f1=args.minimum_module_boundary_f1,
        minimum_transition_boundary_f1=args.minimum_transition_boundary_f1,
    )
    print(json.dumps(report, ensure_ascii=False), flush=True)
    return 0 if report["quality_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
