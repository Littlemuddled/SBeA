#!/usr/bin/env python3
"""生成作者公开 ReID 权重的 Linux operational baseline 审计报告。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sbea_linux.evaluation.reid_operational import (  # noqa: E402
    build_author_reid_operational_report,
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-checkpoint", type=Path, required=True)
    parser.add_argument("--deployment-checkpoint", type=Path, required=True)
    parser.add_argument("--evaluation-summary", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--minimum-macro-top1", type=float, default=0.837034)
    parser.add_argument("--class-names", required=True, help="逗号分隔且顺序固定")
    args = parser.parse_args()
    class_names = [value.strip() for value in args.class_names.split(",") if value.strip()]
    report = build_author_reid_operational_report(
        source_checkpoint=args.source_checkpoint,
        deployment_checkpoint=args.deployment_checkpoint,
        evaluation_summary=args.evaluation_summary,
        output_dir=args.output_dir,
        minimum_macro_top1=args.minimum_macro_top1,
        expected_class_names=class_names,
    )
    print(json.dumps(report, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

