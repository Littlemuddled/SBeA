#!/usr/bin/env python3
"""DLC内部valid快照曲线的提前停止决策入口。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from sbea_linux.evaluation.dlc_early_stopping import analyze_dlc_early_stopping


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--evaluation-summary", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--metric", default="Test error(px)")
    parser.add_argument("--tail-snapshot-count", type=int, default=3)
    parser.add_argument("--material-improvement-px", type=float, default=0.1)
    parser.add_argument("--required-post-lr-iteration", type=int, default=750000)
    args = parser.parse_args()
    report = analyze_dlc_early_stopping(
        evaluation_summary=args.evaluation_summary,
        output_root=args.output_root,
        metric=args.metric,
        tail_snapshot_count=args.tail_snapshot_count,
        material_improvement_px=args.material_improvement_px,
        required_post_lr_iteration=args.required_post_lr_iteration,
    )
    print(json.dumps(report, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
