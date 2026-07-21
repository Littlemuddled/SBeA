#!/usr/bin/env python3
"""审计作者ReID训练CSV并与公开短片manifest比较。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from sbea_linux.evaluation.reid_author_training import audit_author_reid_training


def _mapping(values: list[str], option: str) -> dict[str, Path]:
    result = {}
    for value in values:
        if "=" not in value:
            raise ValueError(f"{option}必须是NAME=/absolute/path")
        name, path_text = value.split("=", 1)
        path = Path(path_text)
        if not name.strip() or not path.is_absolute() or name in result:
            raise ValueError(f"无效{option}: {value}")
        result[name.strip()] = path
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", action="append", required=True)
    parser.add_argument("--public-manifest", action="append", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    report = audit_author_reid_training(
        experiments=_mapping(args.experiment, "--experiment"),
        public_manifests=_mapping(args.public_manifest, "--public-manifest"),
        output_dir=args.output_dir,
    )
    print(json.dumps(report, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

