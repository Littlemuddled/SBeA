#!/usr/bin/env python3
"""独立比较旧50cm ReID裁剪和从源视频新建的副本。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sbea_linux.evaluation.reid_rebuild import audit_rebuilt_reid_crops  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old-root", type=Path, required=True)
    parser.add_argument("--rebuilt-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--expected-inventory-count", type=int, default=9000)
    args = parser.parse_args()
    result = audit_rebuilt_reid_crops(
        old_root=args.old_root,
        rebuilt_root=args.rebuilt_root,
        output_root=args.output_dir,
        expected_inventory_count=args.expected_inventory_count,
    )
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
