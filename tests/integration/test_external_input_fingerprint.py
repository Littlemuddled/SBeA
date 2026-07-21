#!/usr/bin/env python3
"""Ensure changed external intermediates cannot resume an existing stage tree."""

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
    parser.add_argument(
        "--field", choices=("segmentation_root", "pose_root", "reconstruction_npz"),
        required=True,
    )
    parser.add_argument("--alternate", type=Path, required=True)
    parser.add_argument("--stage", required=True)
    parser.add_argument("--device", default="cuda:0")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.alternate.exists():
        raise ValueError(f"Alternate external input does not exist: {args.alternate}")
    payload = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    output_dir = Path(payload["project"]["output_dir"])
    manifest = output_dir / "manifest.json"
    if not manifest.is_file():
        raise RuntimeError(f"Baseline manifest is missing: {manifest}")
    before = manifest.read_bytes()
    payload.setdefault("inputs", {})[args.field] = str(args.alternate)
    with tempfile.TemporaryDirectory(prefix="sbea-external-input-fingerprint-") as temporary:
        config_path = Path(temporary) / "changed.yaml"
        config_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
        process = subprocess.run(
            [
                sys.executable, str(ROOT / "scripts" / "run_pipeline.py"),
                "--config", str(config_path), "--device", args.device,
                "--stages", args.stage,
            ],
            cwd=ROOT,
            text=True,
            capture_output=True,
        )
    combined = process.stdout + process.stderr
    if process.returncode == 0:
        raise AssertionError("Changed external input unexpectedly resumed existing outputs")
    if "different or incompatible config" not in combined:
        raise AssertionError(f"Unexpected fingerprint failure:\n{combined}")
    if before != manifest.read_bytes():
        raise AssertionError("Rejected external input change modified the manifest")
    print(
        json.dumps(
            {
                "success": True,
                "field": args.field,
                "changed_input_rejected": True,
                "return_code": process.returncode,
                "manifest_unchanged": True,
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
