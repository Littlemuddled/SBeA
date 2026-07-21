#!/usr/bin/env python3
"""ReID 跨会话验证和混淆矩阵命令入口。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from sbea_linux.evaluation.reid import evaluate_reid


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--split", choices=("val", "test"), default="val",
        help="选模只能使用val；模型冻结后才可对test运行一次",
    )
    parser.add_argument(
        "--split-policy",
        default="20 cm published session validates 50 cm training session",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    summary = evaluate_reid(
        checkpoint=args.checkpoint.resolve(),
        manifest=args.manifest.resolve(),
        output_root=args.output_root.resolve(),
        device_name=args.device,
        batch_size=args.batch_size,
        workers=args.workers,
        split=args.split,
        split_policy=args.split_policy,
    )
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
