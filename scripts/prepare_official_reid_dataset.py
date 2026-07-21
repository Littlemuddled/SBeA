#!/usr/bin/env python3
"""批量构建公开 10 鼠 EfficientNet-B4 训练与跨场地验证集。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from sbea_linux.data_tools.reid_dataset import build_public_reid_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-root", type=Path, required=True)
    parser.add_argument("--validation-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--frame-stride", type=int, default=1)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    summary = build_public_reid_dataset(
        train_root=args.train_root.resolve(),
        validation_root=args.validation_root.resolve(),
        output_root=args.output_root.resolve(),
        image_size=args.image_size,
        frame_stride=args.frame_stride,
    )
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
