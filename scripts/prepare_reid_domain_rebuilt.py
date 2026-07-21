#!/usr/bin/env python3
"""从公开单鼠多视角视频重建一个ReID域、时间协议和独立test清单。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from sbea_linux.data_tools.reid_dataset import build_public_reid_domain_dataset
from sbea_linux.data_tools.reid_temporal import (
    build_external_reid_manifest,
    build_temporal_reid_manifest,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--temporal-output", type=Path, required=True)
    parser.add_argument("--external-output", type=Path, required=True)
    parser.add_argument("--domain-name", required=True)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--frame-stride", type=int, default=1)
    parser.add_argument("--training-fraction", type=float, default=0.8)
    parser.add_argument("--fps", type=float, default=30.0)
    args = parser.parse_args()
    domain = build_public_reid_domain_dataset(
        source_root=args.source_root,
        output_root=args.output_root,
        domain_name=args.domain_name,
        image_size=args.image_size,
        frame_stride=args.frame_stride,
    )
    source_crops = args.output_root.resolve() / "train"
    temporal = build_temporal_reid_manifest(
        source_root=source_crops,
        output_dir=args.temporal_output.resolve(),
        training_fraction=args.training_fraction,
        fps=args.fps,
    )
    external = build_external_reid_manifest(
        source_root=source_crops,
        output_dir=args.external_output.resolve(),
        split="test",
    )
    result = {
        "success": True,
        "domain": domain,
        "temporal_protocol": temporal,
        "external_test": external,
        "manual_identity_labels": True,
    }
    output = args.output_root.resolve() / "rebuild_summary.json"
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
