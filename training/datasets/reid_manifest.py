#!/usr/bin/env python3
"""从一个或多个按split组织的目录构建确定性ReID清单。"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source-root",
        type=Path,
        action="append",
        required=True,
        help="可重复传入的根目录，默认包含train/<ID>和val/<ID>",
    )
    parser.add_argument(
        "--split",
        action="append",
        choices=("train", "val", "test"),
        dest="splits",
        help="需要写入的split，可重复；省略时保持旧行为train+val",
    )
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    splits = args.splits or ["train", "val"]
    if len(set(splits)) != len(splits):
        raise ValueError(f"Duplicate ReID split arguments: {splits}")
    rows: list[tuple[str, str, str]] = []
    seen_paths: set[Path] = set()
    for source in args.source_root:
        source = source.resolve()
        for split in splits:
            split_root = source / split
            if not split_root.is_dir():
                raise RuntimeError(f"Missing ReID split directory: {split_root}")
            for class_root in sorted(path for path in split_root.iterdir() if path.is_dir()):
                images = sorted(
                    path for path in class_root.iterdir()
                    if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"}
                )
                if not images:
                    raise RuntimeError(f"Empty ReID class directory: {class_root}")
                for image in images:
                    resolved = image.resolve()
                    if resolved in seen_paths:
                        raise RuntimeError(f"Duplicate image path across sources: {resolved}")
                    seen_paths.add(resolved)
                    rows.append((str(resolved), class_root.name, split))
    labels = sorted({label for _, label, _ in rows})
    for split in splits:
        missing = sorted(set(labels) - {label for _, label, item_split in rows if item_split == split})
        if missing:
            raise RuntimeError(f"Classes absent from {split}: {missing}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["path", "label", "split"])
        writer.writerows(rows)
    print(f"manifest={args.output} images={len(rows)} classes={labels} splits={splits}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
