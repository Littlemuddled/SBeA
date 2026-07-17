#!/usr/bin/env python3
"""Validate downstream-only reconstruction/ReID runs using external intermediates."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.io import loadmat


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reconstruction-dir", type=Path, required=True)
    parser.add_argument("--reconstruction-stem", required=True)
    parser.add_argument("--identity-dir", type=Path, required=True)
    parser.add_argument("--identity-id3d", type=Path, required=True)
    parser.add_argument("--reference-reconstruction", type=Path, required=True)
    parser.add_argument("--reference-identity", type=Path, required=True)
    parser.add_argument("--expected-pose-root", type=Path, required=True)
    parser.add_argument("--expected-segmentation-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def read_json(path: Path) -> dict:
    if not path.is_file() or path.stat().st_size == 0:
        raise AssertionError(f"Missing non-empty JSON: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def maximum_array_difference(
    reference: np.lib.npyio.NpzFile,
    candidate: np.lib.npyio.NpzFile,
    names: tuple[str, ...],
) -> dict[str, float]:
    result = {}
    for name in names:
        first = np.asarray(reference[name])
        second = np.asarray(candidate[name])
        if first.shape != second.shape:
            raise AssertionError(f"{name} shape differs: {first.shape} != {second.shape}")
        if first.dtype.kind in "OUS" or second.dtype.kind in "OUS":
            if not np.array_equal(first.astype(str), second.astype(str)):
                raise AssertionError(f"{name} values differ")
            result[name] = 0.0
        else:
            if not np.array_equal(np.isnan(first), np.isnan(second)):
                raise AssertionError(f"{name} NaN mask differs")
            result[name] = float(np.nanmax(np.abs(first.astype(float) - second.astype(float))))
    return result


def main() -> int:
    args = parse_args()
    reconstruction_status = read_json(args.reconstruction_dir / "status.json")
    identity_status = read_json(args.identity_dir / "status.json")
    if reconstruction_status.get("success") is not True or identity_status.get("success") is not True:
        raise AssertionError("External-input stage status is not successful")
    if Path(reconstruction_status.get("pose_root", "")) != args.expected_pose_root:
        raise AssertionError(reconstruction_status)
    if Path(identity_status.get("segmentation_root", "")) != args.expected_segmentation_root:
        raise AssertionError(identity_status)
    expected_reconstruction = (
        args.reconstruction_dir / f"{args.reconstruction_stem}-reconstruction.npz"
    )
    if Path(identity_status.get("reconstruction_npz", "")) != expected_reconstruction:
        raise AssertionError(identity_status)

    with np.load(args.reference_reconstruction, allow_pickle=True) as reference, np.load(
        expected_reconstruction, allow_pickle=True
    ) as candidate:
        reconstruction_differences = maximum_array_difference(
            reference,
            candidate,
            (
                "raw_coords3d", "rotated_coords3d", "identity_coords3d",
                "reprojection_errors", "selected_mapping", "candidate_mean_errors",
                "ground_rotation", "ground_translation", "ground_normal",
            ),
        )
    with np.load(args.reference_identity, allow_pickle=True) as reference, np.load(
        args.identity_dir / "identity_predictions.npz", allow_pickle=True
    ) as candidate:
        identity_differences = maximum_array_difference(
            reference,
            candidate,
            (
                "probabilities", "raw_classes", "raw_ids",
                "restricted_independent_ids", "corrected_ids", "assignment_scores",
                "identity_coords3d", "class_names", "configured_animal_ids",
            ),
        )
        identity_coordinates = np.asarray(candidate["identity_coords3d"], dtype=np.float64)
    if max(reconstruction_differences.values()) > 1e-12:
        raise AssertionError(reconstruction_differences)
    if max(identity_differences.values()) > 1e-12:
        raise AssertionError(identity_differences)
    mat = np.asarray(loadmat(args.identity_id3d)["coords3d"], dtype=np.float64)
    mat_difference = float(
        np.max(np.abs(mat - identity_coordinates.reshape(identity_coordinates.shape[0], -1)))
    )
    if mat_difference != 0.0:
        raise AssertionError(f"External identity MAT differs from NPZ: {mat_difference}")
    identity_summary = read_json(args.identity_dir / "identity_summary.json")
    if (
        identity_summary.get("device") != "cuda:0"
        or not identity_summary.get("gpu")
        or int(identity_summary.get("peak_gpu_memory_bytes", 0)) <= 0
    ):
        raise AssertionError("External-input identity run lacks CUDA evidence")

    result = {
        "success": True,
        "frame_count": int(identity_coordinates.shape[0]),
        "external_pose_root": str(args.expected_pose_root),
        "external_segmentation_root": str(args.expected_segmentation_root),
        "external_reconstruction_npz": str(expected_reconstruction),
        "reconstruction_maximum_absolute_difference": max(
            reconstruction_differences.values()
        ),
        "identity_maximum_absolute_difference": max(identity_differences.values()),
        "identity_mat_npz_maximum_absolute_difference": mat_difference,
        "device": identity_summary["device"],
        "gpu": identity_summary["gpu"],
        "peak_gpu_memory_bytes": identity_summary["peak_gpu_memory_bytes"],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(result, indent=2), encoding="utf-8")
    temporary.replace(args.output)
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
