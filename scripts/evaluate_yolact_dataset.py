#!/usr/bin/env python3
"""公开逐帧分割集上的 YOLACT++ GPU 独立评估入口。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from sbea_linux.evaluation.yolact import evaluate_yolact


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--annotation", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--threshold", type=float, default=0.05)
    parser.add_argument("--maximum-detections", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--montage-count", type=int, default=12)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    summary = evaluate_yolact(
        repo=args.repo.resolve(),
        checkpoint=args.checkpoint.resolve(),
        image_root=args.image_root.resolve(),
        annotation=args.annotation.resolve(),
        output_root=args.output_root.resolve(),
        device_name=args.device,
        threshold=args.threshold,
        maximum_detections=args.maximum_detections,
        batch_size=args.batch_size,
        montage_count=args.montage_count,
    )
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
