#!/usr/bin/env python3
"""Ensure changing an external behavior id3d cannot resume stale outputs."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[2]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--alternate-id3d", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.alternate_id3d.is_file():
        raise ValueError(f"Alternate id3d does not exist: {args.alternate_id3d}")
    payload = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    output_dir = Path(payload["project"]["output_dir"])
    manifest = output_dir / "manifest.json"
    if not manifest.is_file():
        raise RuntimeError(f"Baseline manifest is missing: {manifest}")
    before = manifest.read_bytes()
    payload["behavior"]["social_features"]["input_id3d"] = str(args.alternate_id3d)
    with tempfile.TemporaryDirectory(prefix="sbea-behavior-fingerprint-") as temporary:
        config_path = Path(temporary) / "changed.yaml"
        config_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
        process = subprocess.run(
            [
                sys.executable, str(ROOT / "scripts" / "run_pipeline.py"),
                "--config", str(config_path), "--device", args.device,
                "--stages", "social_features",
            ],
            cwd=ROOT,
            text=True,
            capture_output=True,
        )
    combined = process.stdout + process.stderr
    if process.returncode == 0:
        raise AssertionError("Changed behavior id3d unexpectedly resumed existing outputs")
    if "different or incompatible config" not in combined:
        raise AssertionError(f"Unexpected fingerprint failure:\n{combined}")
    after = manifest.read_bytes()
    if before != after:
        raise AssertionError("Rejected changed input modified the existing manifest")
    print(json.dumps({
        "success": True,
        "changed_input_rejected": True,
        "return_code": process.returncode,
        "manifest_unchanged": True,
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
