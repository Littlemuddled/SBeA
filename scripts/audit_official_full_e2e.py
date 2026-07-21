#!/usr/bin/env python3
"""官方公开全量 Python 端到端结果最终审计入口。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from sbea_linux.evaluation.full_e2e import audit_full_e2e


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    result = audit_full_e2e(
        config=args.config.resolve(), output_root=args.output_root.resolve()
    )
    print(json.dumps(result, ensure_ascii=False))
    return 0 if result["quality_thresholds_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
