#!/usr/bin/env python3
"""Verify quality thresholds fail loudly while preserving a diagnostic report."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--reconstruction-npz", type=Path, required=True)
    parser.add_argument("--pose-root", type=Path, required=True)
    parser.add_argument("--identity-npz", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    payload = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    payload["quality"] = {
        "fail_on_threshold": True,
        "max_nan_fraction": 0.0,
        "max_mean_reprojection_px": 1.0,
        "max_p95_reprojection_px": 1.0,
        "max_frame_mean_reprojection_px": 1.0,
        "max_camera_p95_reprojection_px": 1.0,
        "top_k_reprojection_frames": 1,
    }
    with tempfile.TemporaryDirectory(prefix="sbea-quality-failure-") as temporary:
        root = Path(temporary)
        config_path = root / "strict.yaml"
        output_dir = root / "quality"
        payload["project"]["output_dir"] = str(root / "pipeline")
        payload["project"]["cache_dir"] = str(root / "cache")
        config_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
        command = [
            sys.executable, str(ROOT / "scripts" / "generate_quality_report.py"),
            "--config", str(config_path),
            "--reconstruction-npz", str(args.reconstruction_npz),
            "--pose-root", str(args.pose_root),
            "--identity-npz", str(args.identity_npz),
            "--output-dir", str(output_dir),
        ]
        process = subprocess.run(command, text=True, capture_output=True)
        if process.returncode == 0:
            raise AssertionError("Deliberately impossible quality thresholds passed")
        report_path = output_dir / "quality_report.json"
        if not report_path.is_file():
            raise AssertionError(f"Failure report was not preserved: {process.stderr}")
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if report.get("success") is not False or not report.get("failures"):
            raise AssertionError(f"Failure report did not record threshold errors: {report}")
        for relative in report.get("output_files", []):
            path = output_dir / relative
            if not path.is_file() or path.stat().st_size == 0:
                raise AssertionError(f"Failure diagnostic output is missing: {path}")
        print(json.dumps({
            "success": True,
            "strict_return_code": process.returncode,
            "failure_count": len(report["failures"]),
            "diagnostic_file_count": len(report["output_files"]),
        }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
