#!/usr/bin/env python3
"""Decode and validate packed SBeA segmentation JSON files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from pycocotools import mask as mask_util


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", type=Path, nargs="+")
    parser.add_argument("--expected-frames", type=int, required=True)
    parser.add_argument("--expected-instances", type=int, default=2)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    results = []
    for path in args.paths:
        payload = json.loads(path.read_text(encoding="utf-8"))
        annotations = payload.get("annotations", [])
        if len(annotations) != 1:
            raise RuntimeError(f"{path}: expected one packed annotation")
        segmentations = annotations[0].get("segmentations", [])
        if len(segmentations) != args.expected_frames:
            raise RuntimeError(f"{path}: frame count {len(segmentations)} != {args.expected_frames}")
        pixels = []
        shapes = set()
        none_count = 0
        for frame_index, frame in enumerate(segmentations):
            if len(frame) != args.expected_instances:
                raise RuntimeError(f"{path}: frame {frame_index} has {len(frame)} instances")
            for rle in frame:
                if rle is None:
                    none_count += 1
                    continue
                mask = mask_util.decode(rle)
                shapes.add(tuple(mask.shape))
                pixels.append(int(mask.sum()))
        pixel_array = np.asarray(pixels)
        if none_count or not len(pixel_array) or np.any(pixel_array <= 0):
            raise RuntimeError(f"{path}: none={none_count}, nonpositive={int(np.sum(pixel_array <= 0))}")
        results.append(
            {
                "path": str(path),
                "frames": len(segmentations),
                "instances_per_frame": args.expected_instances,
                "decoded_masks": int(len(pixel_array)),
                "shapes": [list(shape) for shape in sorted(shapes)],
                "none_count": none_count,
                "empty_count": int(np.sum(pixel_array == 0)),
                "pixel_minimum": int(pixel_array.min()),
                "pixel_median": float(np.median(pixel_array)),
                "pixel_maximum": int(pixel_array.max()),
            }
        )
    summary = {"file_count": len(results), "files": results}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
