#!/usr/bin/env python3
"""Independently validate a temporal ReID inference directory."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.io import loadmat


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--id3d", type=Path, required=True)
    parser.add_argument("--baseline-npz", type=Path)
    parser.add_argument("--reference-csv", type=Path)
    parser.add_argument("--reference-track-order", default="0,1")
    parser.add_argument("--expected-frames", type=int, required=True)
    parser.add_argument("--expected-keypoints", type=int, required=True)
    parser.add_argument("--probability-tolerance", type=float, default=1e-3)
    parser.add_argument(
        "--expected-temporal-state-mode", choices=("exact", "beam")
    )
    parser.add_argument("--require-baseline-corrected-equal", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def read_identity_csv(path: Path, frames: int, tracks: int) -> np.ndarray:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.reader(handle))
    values = np.asarray(rows[1 : frames + 1], dtype=object).astype(str)
    if values.shape != (frames, tracks):
        raise RuntimeError(f"Identity CSV shape {values.shape} != {(frames, tracks)}")
    return values


def main() -> int:
    args = parse_args()
    summary_path = args.output_dir / "identity_summary.json"
    predictions_path = args.output_dir / "identity_predictions.npz"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if summary.get("frame_count") != args.expected_frames:
        raise RuntimeError(f"Unexpected summary frame count: {summary.get('frame_count')}")
    if summary.get("identity_correction") != "temporal_viterbi":
        raise RuntimeError("Output was not produced by temporal_viterbi")
    temporal_diagnostics = summary.get("temporal_diagnostics")
    if args.expected_temporal_state_mode is not None:
        if not isinstance(temporal_diagnostics, dict) or temporal_diagnostics.get(
            "state_mode_resolved"
        ) != args.expected_temporal_state_mode:
            raise RuntimeError(
                f"Temporal state mode is not {args.expected_temporal_state_mode}: "
                f"{temporal_diagnostics}"
            )
    if not str(summary.get("device", "")).startswith("cuda") or not summary.get("gpu"):
        raise RuntimeError("Summary does not prove CUDA inference")
    if int(summary.get("peak_gpu_memory_bytes", 0)) <= 0:
        raise RuntimeError("Summary reports no allocated GPU memory")
    for relative in summary.get("output_files", []):
        path = args.output_dir / relative
        if not path.is_file() or path.stat().st_size == 0:
            raise RuntimeError(f"Missing declared output: {path}")

    with np.load(predictions_path, allow_pickle=True) as payload:
        probabilities = np.asarray(payload["probabilities"], dtype=np.float64)
        corrected = np.asarray(payload["corrected_ids"], dtype=object).astype(str)
        independent = np.asarray(
            payload["restricted_independent_ids"], dtype=object
        ).astype(str)
        coordinates = np.asarray(payload["identity_coords3d"], dtype=np.float64)
        animal_ids = np.asarray(
            payload["configured_animal_ids"], dtype=object
        ).astype(str).tolist()
    tracks = len(animal_ids)
    expected_coordinate_shape = (
        args.expected_frames, tracks, args.expected_keypoints, 3
    )
    if probabilities.shape[:2] != (args.expected_frames, tracks):
        raise RuntimeError(f"Unexpected probability shape: {probabilities.shape}")
    if corrected.shape != (args.expected_frames, tracks):
        raise RuntimeError(f"Unexpected corrected identity shape: {corrected.shape}")
    if coordinates.shape != expected_coordinate_shape:
        raise RuntimeError(
            f"Identity coordinate shape {coordinates.shape} != {expected_coordinate_shape}"
        )
    if not np.isfinite(probabilities).all() or not np.isfinite(coordinates).all():
        raise RuntimeError("Predictions contain non-finite values")
    if any(set(row.tolist()) != set(animal_ids) for row in corrected):
        raise RuntimeError("Corrected identities are not bijective in every frame")

    csv_values = read_identity_csv(
        args.output_dir / "corrpredid.csv", args.expected_frames, tracks
    )
    if not np.array_equal(csv_values, corrected):
        raise RuntimeError("corrpredid.csv differs from identity_predictions.npz")
    mat_values = np.asarray(loadmat(args.id3d)["coords3d"], dtype=np.float64)
    if mat_values.shape != (args.expected_frames, tracks * args.expected_keypoints * 3):
        raise RuntimeError(f"Unexpected id3d MAT shape: {mat_values.shape}")
    flat_coordinates = coordinates.reshape(args.expected_frames, -1)
    mat_maximum_error = float(np.max(np.abs(mat_values - flat_coordinates)))
    if mat_maximum_error != 0:
        raise RuntimeError(f"MAT and NPZ identity coordinates differ: {mat_maximum_error}")

    centers = coordinates.mean(axis=2)
    jumps = np.linalg.norm(np.diff(centers, axis=0), axis=2)
    switch_frames = (
        np.flatnonzero(np.any(corrected[1:] != corrected[:-1], axis=1)) + 1
    ).tolist()
    recomputed_jump = {
        "mean": float(jumps.mean()),
        "p95": float(np.percentile(jumps, 95)),
        "maximum": float(jumps.max()),
        "sum": float(jumps.sum()),
    }
    for key, value in recomputed_jump.items():
        if abs(value - float(summary["identity_center_jump"][key])) > 1e-9:
            raise RuntimeError(f"Summary identity jump mismatch for {key}")

    baseline_comparison = None
    if args.baseline_npz:
        with np.load(args.baseline_npz, allow_pickle=True) as baseline:
            baseline_probabilities = np.asarray(baseline["probabilities"], dtype=np.float64)
            baseline_independent = np.asarray(
                baseline["restricted_independent_ids"], dtype=object
            ).astype(str)
            baseline_corrected = np.asarray(
                baseline["corrected_ids"], dtype=object
            ).astype(str)
        probability_delta = np.abs(probabilities - baseline_probabilities)
        probability_error = float(probability_delta.max())
        if probability_error > args.probability_tolerance:
            raise RuntimeError(
                f"Temporal run probabilities differ from baseline by {probability_error}"
            )
        if not np.array_equal(independent, baseline_independent):
            raise RuntimeError("Independent configured-class predictions changed from baseline")
        different_corrected_frames = np.flatnonzero(
            np.any(corrected != baseline_corrected, axis=1)
        ).tolist()
        if args.require_baseline_corrected_equal and different_corrected_frames:
            raise RuntimeError(
                f"Corrected identities differ from baseline at {different_corrected_frames}"
            )
        baseline_comparison = {
            "probability_maximum_absolute_error": probability_error,
            "probability_mean_absolute_error": float(probability_delta.mean()),
            "probability_p95_absolute_error": float(np.percentile(probability_delta, 95)),
            "probability_tolerance": args.probability_tolerance,
            "independent_ids_equal": True,
            "different_corrected_frames": different_corrected_frames,
        }

    reference_comparison = None
    if args.reference_csv:
        order = [int(value) for value in args.reference_track_order.split(",")]
        if sorted(order) != list(range(tracks)):
            raise ValueError(f"Invalid reference track order: {order}")
        reference = read_identity_csv(
            args.reference_csv, args.expected_frames, tracks
        )[:, order]
        reference_comparison = {
            "frame_accuracy": float(np.mean(np.all(corrected == reference, axis=1))),
            "mismatched_frames": np.flatnonzero(
                np.any(corrected != reference, axis=1)
            ).tolist(),
        }

    validation = {
        "success": True,
        "frame_count": args.expected_frames,
        "track_count": tracks,
        "keypoint_count": args.expected_keypoints,
        "probability_shape": list(probabilities.shape),
        "coordinate_shape": list(coordinates.shape),
        "nan_count": int(np.isnan(coordinates).sum()),
        "switch_frames": switch_frames,
        "identity_center_jump": recomputed_jump,
        "mat_npz_maximum_absolute_error": mat_maximum_error,
        "baseline_comparison": baseline_comparison,
        "reference_comparison": reference_comparison,
        "device": summary["device"],
        "gpu": summary["gpu"],
        "peak_gpu_memory_bytes": summary["peak_gpu_memory_bytes"],
        "temporal_diagnostics": temporal_diagnostics,
        "output_files": [args.output.name],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(validation, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(args.output)
    print(json.dumps(validation, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
