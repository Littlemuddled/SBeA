#!/usr/bin/env python3
"""按统一流水线计划构建不泄漏的自定义多视角ReID数据集。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sbea_linux.data_tools.reid_custom import build_custom_reid_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    payload = json.loads(args.plan.read_text(encoding="utf-8"))
    if payload.get("schema_version") != 1:
        raise ValueError(f"Unsupported ReID dataset plan: {payload.get('schema_version')!r}")
    summary = build_custom_reid_dataset(
        sessions=payload["sessions"],
        camera_order=payload["camera_order"],
        expected_animal_ids=payload["animal_ids"],
        output_root=args.output_dir,
        image_size=int(payload.get("image_size", 224)),
        frame_stride=int(payload.get("frame_stride", 1)),
        maximum_frames=payload.get("maximum_frames"),
    )
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
