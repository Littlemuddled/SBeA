#!/usr/bin/env python3
"""从论文公开的 4 视角×2 鼠 pose CSV 创建全量 DLC 训练工程。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from sbea_linux.data_tools.dlc_public import build_public_dlc_project


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--project-name", default="sbea_public_pose")
    parser.add_argument("--scorer", default="sbea_public")
    parser.add_argument("--crop-size", type=int, default=320)
    parser.add_argument("--training-fraction", type=float, default=0.8)
    parser.add_argument("--likelihood-threshold", type=float, default=0.5)
    parser.add_argument("--margin-fraction", type=float, default=0.25)
    parser.add_argument("--create-training-dataset", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    summary = build_public_dlc_project(
        source_root=args.source_root.resolve(),
        output_root=args.output_root.resolve(),
        project_name=args.project_name,
        scorer=args.scorer,
        crop_size=args.crop_size,
        training_fraction=args.training_fraction,
        likelihood_threshold=args.likelihood_threshold,
        margin_fraction=args.margin_fraction,
        create_training_dataset=args.create_training_dataset,
    )
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
