#!/usr/bin/env python3
"""独立复验ReID社会视频伪标签、人工valid隔离和全部图片。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sbea_linux.evaluation.reid_pseudolabel import (  # noqa: E402
    validate_reid_pseudolabel_dataset,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="独立复验输出目录；默认仍写dataset-root/validation",
    )
    parser.add_argument("--minimum-pseudolabel-count", type=int, default=1)
    parser.add_argument(
        "--forbidden-input-root", type=Path, action="append", default=[],
        help="禁止任何伪标签会话输入落入该目录；可重复传入",
    )
    parser.add_argument(
        "--mapping-reference-override",
        type=Path,
        action="append",
        default=[],
        help=(
            "原登记3D映射参考不可读时使用的恢复副本；可重复传入，"
            "每个副本必须与登记大小和SHA-256完全一致"
        ),
    )
    args = parser.parse_args()
    result = validate_reid_pseudolabel_dataset(
        args.dataset_root,
        minimum_pseudolabel_count=args.minimum_pseudolabel_count,
        forbidden_input_roots=args.forbidden_input_root,
        mapping_reference_overrides=args.mapping_reference_override,
        output_dir=args.output_dir,
    )
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
