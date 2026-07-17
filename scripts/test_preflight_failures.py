#!/usr/bin/env python3
"""Negative regression cases for multi-view dataset preflight."""

from __future__ import annotations

import argparse
import copy
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    return parser.parse_args()


def expect_failure(payload: dict, root: Path, name: str, expected: str) -> None:
    config_path = root / f"{name}.yaml"
    output = root / f"{name}_output"
    config_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    process = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "preflight_dataset.py"),
         "--config", str(config_path), "--output-dir", str(output)],
        cwd=ROOT, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
    )
    if process.returncode == 0 or expected not in process.stdout:
        raise AssertionError(
            f"{name} did not fail as expected ({expected!r}):\n{process.stdout}"
        )
    if (output / "preflight_summary.json").exists():
        raise AssertionError(f"{name} wrote a false-success summary")


def main() -> int:
    args = parse_args()
    base = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        fps = copy.deepcopy(base)
        fps["dataset"]["fps"] = 29.0
        expect_failure(fps, root, "fps_mismatch", "FPS mismatch")

        sync = copy.deepcopy(base)
        sync["dataset"]["cameras"][0]["sync_offset_frames"] = 1
        expect_failure(sync, root, "sync_out_of_bounds", "outside camera-0")

        duplicate = copy.deepcopy(base)
        duplicate["dataset"]["cameras"][1]["calibration_index"] = duplicate["dataset"]["cameras"][0]["calibration_index"]
        expect_failure(duplicate, root, "duplicate_calibration", "calibration_index values must be unique")
    print({"success": True, "negative_cases": 3})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
