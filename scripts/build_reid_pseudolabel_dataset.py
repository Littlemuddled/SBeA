#!/usr/bin/env python3
"""按显式计划构建公开社会视频ReID伪标签训练消融。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sbea_linux.data_tools.reid_pseudolabel import (  # noqa: E402
    build_reid_pseudolabel_dataset,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--base-manifest", type=Path)
    parser.add_argument("--minimum-mapping-margin-px", type=float)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    if args.base_manifest is not None:
        plan["base_manifest"] = str(args.base_manifest.resolve())
    if args.minimum_mapping_margin_px is not None:
        if args.minimum_mapping_margin_px <= 0:
            raise ValueError("--minimum-mapping-margin-px must be positive")
        plan["minimum_mapping_margin_px"] = args.minimum_mapping_margin_px
    summary = build_reid_pseudolabel_dataset(plan, args.output_dir)
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
