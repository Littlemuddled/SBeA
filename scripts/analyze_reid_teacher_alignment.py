#!/usr/bin/env python3
"""从已缓存logits审计ReID教师与不同训练来源标签的一致性。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from sbea_linux.evaluation.reid_teacher_alignment import (
    analyze_reid_teacher_alignment,
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--group-root",
        action="append",
        required=True,
        help="重复传入NAME=/absolute/root，所有train图片必须恰好命中一个分组",
    )
    args = parser.parse_args()
    groups: dict[str, Path] = {}
    for value in args.group_root:
        if "=" not in value:
            raise ValueError("--group-root必须是NAME=/absolute/root")
        name, raw_path = value.split("=", 1)
        path = Path(raw_path)
        if not name.strip() or not path.is_absolute() or name in groups:
            raise ValueError(f"无效或重复的--group-root: {value}")
        groups[name] = path
    report = analyze_reid_teacher_alignment(
        manifest=args.manifest,
        cache=args.cache,
        output_dir=args.output_dir,
        group_roots=groups,
    )
    print(json.dumps(report, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
