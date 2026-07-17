#!/usr/bin/env python3
"""Create Linux SBeA multi-view identity crops from videos and RLE JSONs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sbea_linux.reid import create_multiview_crop, load_segmentations


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--videos", type=Path, nargs="+", required=True)
    parser.add_argument("--segmentations", type=Path, nargs="+", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--record", required=True)
    parser.add_argument("--animal-id", required=True)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--validation-ratio", type=float, default=0.2)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if len(args.videos) != len(args.segmentations):
        raise ValueError("--videos and --segmentations must contain the same camera count")
    if not 0 <= args.validation_ratio < 1:
        raise ValueError("--validation-ratio must be in [0, 1)")
    segmentations = [load_segmentations(path) for path in args.segmentations]
    captures = [cv2.VideoCapture(str(path)) for path in args.videos]
    if not all(capture.isOpened() for capture in captures):
        raise RuntimeError("At least one identity video could not be opened")
    video_counts = [int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) for capture in captures]
    frame_count = min(*video_counts, *(len(items) for items in segmentations))
    if args.max_frames is not None:
        frame_count = min(frame_count, args.max_frames)
    if frame_count < 1:
        raise RuntimeError("No synchronized frames available")
    split_index = int(frame_count * (1 - args.validation_ratio))
    written = []
    image_size = (args.image_size, args.image_size)
    for frame_index in range(frame_count):
        decoded = [capture.read() for capture in captures]
        if not all(ok for ok, _ in decoded):
            raise RuntimeError(f"Cannot read synchronized frame {frame_index}")
        crop = create_multiview_crop(
            [frame for _, frame in decoded],
            [items[frame_index] for items in segmentations],
            image_size,
        )
        split = "train" if frame_index < split_index else "val"
        path = args.output_dir / split / args.animal_id / f"{args.record}_{frame_index}.jpg"
        path.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(path), crop):
            raise RuntimeError(f"Failed to write {path}")
        written.append(path)
    for capture in captures:
        capture.release()
    summary = {
        "record": args.record,
        "animal_id": args.animal_id,
        "camera_count": len(captures),
        "frame_count": frame_count,
        "image_size": list(image_size),
        "split_index": split_index,
        "train_count": split_index,
        "validation_count": frame_count - split_index,
        "output_dir": str(args.output_dir),
        "first": str(written[0]),
        "last": str(written[-1]),
    }
    (args.output_dir / "crop_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
