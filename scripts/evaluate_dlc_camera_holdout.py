#!/usr/bin/env python3
"""在完整外部相机留出集上评价 DLC TensorFlow checkpoint。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from sbea_linux.evaluation.dlc_holdout import evaluate_dlc_camera_holdout


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-prefix", type=Path, required=True)
    parser.add_argument("--label-h5", type=Path, required=True)
    parser.add_argument("--source-project-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--crop-size", type=int, default=320)
    parser.add_argument("--locref-stdev", type=float, default=7.2801)
    parser.add_argument("--pcutoff", type=float, default=0.6)
    parser.add_argument("--maximum-mean-error-px", type=float)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    summary = evaluate_dlc_camera_holdout(
        checkpoint_prefix=args.checkpoint_prefix,
        label_h5=args.label_h5,
        source_project_root=args.source_project_root,
        output_root=args.output_root,
        gpu=args.gpu,
        crop_size=args.crop_size,
        locref_stdev=args.locref_stdev,
        pcutoff=args.pcutoff,
        maximum_mean_error_px=args.maximum_mean_error_px,
    )
    print(json.dumps(summary, ensure_ascii=False))
    return 0 if summary["quality_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())

