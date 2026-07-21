#!/usr/bin/env python3
"""从公开50cm单鼠视频重建裁剪并生成80/20时间隔离manifest。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sbea_linux.data_tools.reid_dataset import (  # noqa: E402
    build_public_reid_domain_dataset,
)
from sbea_linux.data_tools.reid_temporal import (  # noqa: E402
    build_temporal_reid_manifest,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--protocol-output", type=Path, required=True)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--frame-stride", type=int, default=1)
    parser.add_argument("--training-fraction", type=float, default=0.8)
    parser.add_argument("--fps", type=float, default=30.0)
    args = parser.parse_args()
    domain = build_public_reid_domain_dataset(
        source_root=args.source_root,
        output_root=args.output_root,
        domain_name="public_50cm_single_mouse_20220803_rebuilt",
        image_size=args.image_size,
        frame_stride=args.frame_stride,
    )
    temporal = build_temporal_reid_manifest(
        source_root=args.output_root.resolve() / "train",
        output_dir=args.protocol_output.resolve(),
        training_fraction=args.training_fraction,
        fps=args.fps,
    )
    result = {
        "success": True,
        "domain": domain,
        "temporal_protocol": temporal,
        "manual_identity_labels": True,
        "external_20cm_used": False,
    }
    output = args.protocol_output.resolve() / "rebuild_summary.json"
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
