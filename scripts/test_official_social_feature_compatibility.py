#!/usr/bin/env python3
"""Compare the generalized builder against an existing released two-animal result."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--id3d", type=Path, required=True)
    parser.add_argument("--reference-npz", type=Path, required=True)
    parser.add_argument("--fps", type=float, required=True)
    parser.add_argument("--animal-count", type=int, default=2)
    parser.add_argument("--keypoint-count", type=int, required=True)
    parser.add_argument("--center-keypoint", type=int, required=True)
    parser.add_argument("--scale-keypoint", type=int, required=True)
    parser.add_argument("--target-length", type=float, required=True)
    parser.add_argument("--speed-smoothing-span", type=int, required=True)
    parser.add_argument("--selection", required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    with tempfile.TemporaryDirectory(prefix="sbea-social-compatibility-") as temporary:
        output = Path(temporary)
        command = [
            sys.executable, str(ROOT / "scripts" / "build_social_features.py"),
            "--id3d", str(args.id3d), "--output-dir", str(output),
            "--fps", str(args.fps), "--animal-count", str(args.animal_count),
            "--keypoint-count", str(args.keypoint_count),
            "--center-keypoint", str(args.center_keypoint),
            "--scale-keypoint", str(args.scale_keypoint),
            "--target-length", str(args.target_length),
            "--speed-smoothing-span", str(args.speed_smoothing_span),
            "--selection", args.selection,
        ]
        subprocess.run(command, check=True, capture_output=True, text=True)
        maximum_errors = {}
        with np.load(args.reference_npz) as reference, np.load(
            output / "social_features.npz"
        ) as actual:
            for name in (
                "trajectories_xyz", "centered_xyz", "scale_factors", "speed",
                "dist_body", "selseg", "selection",
            ):
                if name not in reference.files or name not in actual.files:
                    raise AssertionError(f"Missing comparison array: {name}")
                if reference[name].shape != actual[name].shape:
                    raise AssertionError(
                        f"{name} shape changed: {reference[name].shape} != {actual[name].shape}"
                    )
                maximum_errors[name] = float(
                    np.max(np.abs(reference[name].astype(float) - actual[name].astype(float)))
                )
        maximum = max(maximum_errors.values())
        if maximum > 1e-12:
            raise AssertionError(f"Released two-animal feature changed: {maximum_errors}")
        summary = json.loads(
            (output / "social_features_summary.json").read_text(encoding="utf-8")
        )
        if summary.get("animal_pair_count") != 1 or summary.get(
            "animal_pairs_zero_based"
        ) != [[0, 1]]:
            raise AssertionError(summary)
        print(
            json.dumps(
                {
                    "success": True,
                    "frame_count": summary["frame_count"],
                    "animal_count": summary["animal_count"],
                    "keypoint_count": summary["keypoint_count"],
                    "maximum_absolute_error": maximum,
                    "per_array_maximum_absolute_error": maximum_errors,
                }
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
