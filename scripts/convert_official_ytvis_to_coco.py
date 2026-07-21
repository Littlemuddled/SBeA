#!/usr/bin/env python3
"""将公开 SBeA YTVIS 标注零拷贝转换为 YOLACT++ 可读的逐帧 COCO。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from sbea_linux.data_tools.ytvis import convert_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    summary = convert_dataset(args.dataset_root.resolve(), args.output_root.resolve())
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
