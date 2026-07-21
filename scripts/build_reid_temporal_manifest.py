#!/usr/bin/env python3
"""公开单鼠短片的同会话80/20时间切分ReID清单入口。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from sbea_linux.data_tools.reid_temporal import build_temporal_reid_manifest


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--training-fraction", type=float, default=0.8)
    parser.add_argument("--fps", type=float, default=30.0)
    args = parser.parse_args()
    summary = build_temporal_reid_manifest(
        source_root=args.source_root,
        output_dir=args.output_dir,
        training_fraction=args.training_fraction,
        fps=args.fps,
    )
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

