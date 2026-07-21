#!/usr/bin/env python3
"""按训练相机内部验证误差选择DLC快照。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from sbea_linux.evaluation.dlc_selection import select_dlc_snapshot


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--evaluation-summary", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--metric", default="Test error(px)")
    parser.add_argument("--update-config", action="store_true")
    args = parser.parse_args()
    summary = select_dlc_snapshot(
        evaluation_summary=args.evaluation_summary,
        config=args.config,
        output_root=args.output_root,
        metric=args.metric,
        update_config=args.update_config,
    )
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

