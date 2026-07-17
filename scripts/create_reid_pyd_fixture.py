#!/usr/bin/env python3
"""Slice an official segmentation JSON for a tiny Windows-PYD crop fixture."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-json", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--frames", type=int, default=30)
    parser.add_argument("--video", required=True)
    args = parser.parse_args()
    payload = json.loads(args.source_json.read_text(encoding="utf-8"))
    annotations = payload["annotations"]
    if len(annotations) != 1:
        raise RuntimeError(f"Expected one annotation track container, got {len(annotations)}")
    segmentations = annotations[0]["segmentations"]
    if len(segmentations) < args.frames:
        raise RuntimeError(f"Only {len(segmentations)} segmentations for {args.frames} frames")
    output = {
        **{key: value for key, value in payload.items() if key != "annotations"},
        "video": args.video,
        "frame_count": args.frames,
        "annotations": [{**annotations[0], "segmentations": segmentations[: args.frames]}],
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(output, separators=(",", ":")), encoding="utf-8")
    if args.output_json.stat().st_size == 0:
        raise RuntimeError("Fixture JSON is empty")
    print(json.dumps({"output": str(args.output_json), "frames": args.frames}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
