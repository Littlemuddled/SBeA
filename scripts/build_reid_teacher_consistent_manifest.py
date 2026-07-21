#!/usr/bin/env python3
"""构建只含人工训练图和教师一致伪标签的ReID manifest。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from sbea_linux.data_tools.reid_teacher_filter import (
    build_teacher_consistent_reid_manifest,
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--alignment-summary", type=Path, required=True)
    parser.add_argument("--alignment-predictions", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--pseudolabel-group", default="pseudolabel")
    parser.add_argument("--minimum-confidence", type=float, default=0.0)
    args = parser.parse_args()
    summary = build_teacher_consistent_reid_manifest(
        source_manifest=args.source_manifest,
        alignment_summary=args.alignment_summary,
        alignment_predictions=args.alignment_predictions,
        output_dir=args.output_dir,
        pseudolabel_group=args.pseudolabel_group,
        minimum_confidence=args.minimum_confidence,
    )
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
