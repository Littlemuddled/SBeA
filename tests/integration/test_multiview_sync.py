#!/usr/bin/env python3
"""Regression test for residual-lag sign and strict mismatch handling."""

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
    parser.add_argument("--shift-frames", type=int, default=7)
    parser.add_argument("--sample-frame-count", type=int, default=850)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.shift_frames < 2:
        raise ValueError("shift-frames must be at least 2")
    source = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    cameras = source["dataset"]["cameras"]
    if len(cameras) < 2:
        raise ValueError("At least two cameras are required")
    original_stop = source["dataset"].get("frame_stop")
    if original_stop is None:
        raise ValueError("Test fixture requires a finite dataset.frame_stop")
    source["dataset"]["frame_stop"] = int(original_stop) - args.shift_frames
    cameras[1]["sync_offset_frames"] = int(cameras[1].get("sync_offset_frames", 0)) + args.shift_frames

    with tempfile.TemporaryDirectory(prefix="sbea-sync-test-") as temporary:
        root = Path(temporary)
        config_path = root / "shifted.yaml"
        output_dir = root / "output"
        source["project"]["name"] = "sync_shift_regression"
        source["project"]["output_dir"] = str(root / "pipeline-output")
        source["project"]["cache_dir"] = str(root / "cache")
        config_path.write_text(yaml.safe_dump(source, sort_keys=False), encoding="utf-8")
        command = [
            sys.executable,
            "-m",
            "sbea.multiview.synchronization",
            "--config", str(config_path),
            "--output-dir", str(output_dir),
            "--sample-frame-count", str(args.sample_frame_count),
            "--max-lag-frames", str(max(15, args.shift_frames + 5)),
            "--fail-on-confident-mismatch",
        ]
        process = subprocess.run(command, text=True, capture_output=True)
        summary_path = output_dir / "sync_summary.json"
        if process.returncode == 0:
            raise AssertionError(
                "Strict shifted-camera test unexpectedly succeeded:\n"
                + process.stdout
                + process.stderr
            )
        if not summary_path.is_file():
            raise AssertionError(f"Failure summary was not written: {process.stderr}")
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        report = summary["cameras"][1]
        expected_lag = -args.shift_frames
        if abs(int(report["residual_lag_frames"]) - expected_lag) > 1:
            raise AssertionError(
                f"Expected residual lag near {expected_lag}, received {report}"
            )
        original_offset = int(cameras[1]["sync_offset_frames"]) - args.shift_frames
        if abs(int(report["suggested_sync_offset_frames"]) - original_offset) > 1:
            raise AssertionError(
                f"Suggested offset did not recover original alignment: {report}"
            )
        if report["name"] not in summary["confident_mismatch_cameras"]:
            raise AssertionError(f"Shifted camera was not marked as confident mismatch: {report}")
        if summary["success"] is not False:
            raise AssertionError("Strict mismatch summary must record success=false")
        print(json.dumps({
            "success": True,
            "injected_shift_frames": args.shift_frames,
            "measured_residual_lag_frames": report["residual_lag_frames"],
            "suggested_sync_offset_frames": report["suggested_sync_offset_frames"],
            "peak_correlation": report["peak_correlation"],
            "strict_return_code": process.returncode,
        }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
