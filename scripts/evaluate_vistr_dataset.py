#!/usr/bin/env python3
"""在公开 valid/test YTVIS 划分上验证 VisTR 的命令入口。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from sbea_linux.evaluation.vistr import evaluate_vistr


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--split", choices=("valid", "test"), default="valid")
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--maximum-videos", type=int)
    parser.add_argument("--maximum-frames", type=int)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    summary = evaluate_vistr(
        repo=args.repo,
        checkpoint=args.checkpoint,
        dataset_root=args.dataset_root.resolve(),
        split=args.split,
        output_root=args.output_root.resolve(),
        device_name=args.device,
        maximum_videos=args.maximum_videos,
        maximum_frames=args.maximum_frames,
    )
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
