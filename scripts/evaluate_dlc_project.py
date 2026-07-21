#!/usr/bin/env python3
"""DeepLabCut 工程独立验证命令入口。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from sbea_linux.evaluation.dlc import evaluate_dlc


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--shuffle", type=int, default=1)
    parser.add_argument("--training-set-index", type=int, default=0)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument(
        "--plot-all-labeled-images",
        action="store_true",
        help="让 DLC 为每张图写独立 PNG；全量评估默认只写抽样拼图以节省空间",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    summary = evaluate_dlc(
        config=args.config,
        output_root=args.output_root.resolve(),
        shuffle=args.shuffle,
        training_set_index=args.training_set_index,
        gpu=args.gpu,
        plot_all_labeled_images=args.plot_all_labeled_images,
    )
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
