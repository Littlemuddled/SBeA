#!/usr/bin/env python3
"""独立验收四类模型的valid/test结果，不依赖3D和行为阶段。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sbea_linux.evaluation.aggregate import EVALUATION_NAMES, audit_model_evaluations


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument(
        "--required",
        default=",".join(EVALUATION_NAMES),
        help="逗号分隔的评价目录名；默认严格要求全部六项",
    )
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    required = tuple(value.strip() for value in args.required.split(",") if value.strip())
    result = audit_model_evaluations(
        output_root=args.output_root,
        required=required,
        write_outputs=not args.check_only,
    )
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
