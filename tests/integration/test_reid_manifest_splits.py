#!/usr/bin/env python3
"""验证ReID训练/验证清单与独立test清单不会互相泄漏。"""

from __future__ import annotations

import csv
import json
import subprocess
import sys
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def read_rows(path: Path) -> list[dict[str, str]]:
    return list(csv.DictReader(path.open(encoding="utf-8")))


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="sbea-reid-splits-") as temporary:
        source = Path(temporary) / "source"
        for split in ("train", "val", "test"):
            for identity in ("mouse_01", "mouse_02"):
                root = source / split / identity
                root.mkdir(parents=True, exist_ok=True)
                # 清单构建只验证文件契约；真实解码由训练/评价Dataset负责。
                (root / f"{split}_{identity}.jpg").write_bytes(b"manifest-probe")

        default_manifest = Path(temporary) / "train_val.csv"
        default_run = subprocess.run(
            [
                sys.executable,
                "-m",
                "training.datasets.reid_manifest",
                "--source-root",
                str(source),
                "--output",
                str(default_manifest),
            ],
            cwd=ROOT,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        if default_run.returncode != 0:
            raise AssertionError(default_run.stdout)
        default_rows = read_rows(default_manifest)
        if {row["split"] for row in default_rows} != {"train", "val"}:
            raise AssertionError("Default ReID manifest included test or omitted train/val")

        test_manifest = Path(temporary) / "test.csv"
        test_run = subprocess.run(
            [
                sys.executable,
                "-m",
                "training.datasets.reid_manifest",
                "--source-root",
                str(source),
                "--split",
                "test",
                "--output",
                str(test_manifest),
            ],
            cwd=ROOT,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        if test_run.returncode != 0:
            raise AssertionError(test_run.stdout)
        test_rows = read_rows(test_manifest)
        if {row["split"] for row in test_rows} != {"test"}:
            raise AssertionError("Explicit ReID test manifest contains a non-test split")
        if {row["path"] for row in default_rows} & {row["path"] for row in test_rows}:
            raise AssertionError("ReID train/val and test manifests share image paths")

    print(
        json.dumps(
            {
                "success": True,
                "default_splits": ["train", "val"],
                "test_split_isolated": True,
                "train_val_rows": len(default_rows),
                "test_rows": len(test_rows),
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
