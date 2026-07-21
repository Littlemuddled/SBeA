#!/usr/bin/env python3
"""从现有公开 DLC 工程构建按相机隔离的训练/外部验证工程。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from sbea_linux.data_tools.dlc_camera_holdout import build_camera_holdout_project


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-config", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument(
        "--training-cameras",
        required=True,
        help="逗号分隔的 labeled-data 目录名，例如 camera-1,camera-2,camera-3",
    )
    parser.add_argument("--holdout-camera", required=True)
    parser.add_argument("--training-fraction", type=float, default=0.9)
    parser.add_argument("--create-training-dataset", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cameras = [value.strip() for value in args.training_cameras.split(",") if value.strip()]
    summary = build_camera_holdout_project(
        source_config=args.source_config,
        output_root=args.output_root,
        training_cameras=cameras,
        holdout_camera=args.holdout_camera,
        training_fraction=args.training_fraction,
        create_training_dataset=args.create_training_dataset,
    )
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

