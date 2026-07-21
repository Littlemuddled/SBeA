#!/usr/bin/env python3
"""自定义单鼠多视角ReID会话裁剪的兼容入口。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sbea_linux.data_tools.reid_custom import build_custom_reid_session


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--videos", type=Path, nargs="+", required=True)
    parser.add_argument("--segmentations", type=Path, nargs="+", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--record", required=True)
    parser.add_argument("--animal-id", required=True)
    parser.add_argument("--split", choices=("train", "val", "test"), required=True)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--frame-stride", type=int, default=1)
    parser.add_argument("--video-start-frames")
    parser.add_argument("--segmentation-start-indices")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    parse_list = lambda value: (
        [int(item) for item in value.split(",")] if value is not None else None
    )
    summary = build_custom_reid_session(
        videos=args.videos,
        segmentations=args.segmentations,
        output_root=args.output_dir,
        record=args.record,
        animal_id=args.animal_id,
        split=args.split,
        image_size=args.image_size,
        frame_stride=args.frame_stride,
        maximum_frames=args.max_frames,
        video_start_frames=parse_list(args.video_start_frames),
        segmentation_start_indices=parse_list(args.segmentation_start_indices),
    )
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
