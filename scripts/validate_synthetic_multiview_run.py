#!/usr/bin/env python3
"""Independently validate the configurable 3-camera/3-animal/5-keypoint fixture."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.io import loadmat


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--maximum-raw-rmse", type=float, default=0.01)
    return parser.parse_args()


def read_json(path: Path) -> dict:
    if not path.is_file() or path.stat().st_size == 0:
        raise AssertionError(f"Missing non-empty JSON: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    args = parse_args()
    root = args.root.resolve()
    fixture = read_json(root / "fixture_summary.json")
    frame_count, camera_count, animal_count, keypoint_count = (
        int(fixture["frame_count"]), int(fixture["camera_count"]),
        int(fixture["animal_count"]), int(fixture["keypoint_count"]),
    )
    if (camera_count, animal_count, keypoint_count) != (3, 3, 5):
        raise AssertionError("Fixture no longer exercises non-official dimensions")
    output = root / "outputs"
    stage_names = [
        "preflight", "sync_check", "reconstruction", "quality_report",
        "social_features", "behavior_l1", "behavior_l2_init",
        "behavior_l2_aca", "behavior_map",
    ]
    for stage in stage_names:
        status = read_json(output / "stages" / stage / "status.json")
        if status.get("success") is not True:
            raise AssertionError(f"Stage did not succeed: {stage}: {status}")

    with np.load(root / "data" / "ground_truth_3d.npz") as truth_payload:
        truth = np.asarray(truth_payload["identity_coords3d"], dtype=np.float64)
        instance_order = np.asarray(
            truth_payload["identity_order_by_instance"], dtype=np.int64
        )
    reconstruction_dir = output / "stages" / "reconstruction"
    reconstruction_path = reconstruction_dir / "synthetic-3x3x5-reconstruction.npz"
    with np.load(reconstruction_path, allow_pickle=True) as payload:
        raw = np.asarray(payload["raw_coords3d"], dtype=np.float64)
        identity = np.asarray(payload["identity_coords3d"], dtype=np.float64)
        mapping = np.asarray(payload["selected_mapping"], dtype=np.int64)
        errors = np.asarray(payload["selected_reprojection_errors"], dtype=np.float64)
    expected_shape = (frame_count, animal_count, keypoint_count, 3)
    if raw.shape != expected_shape or identity.shape != expected_shape:
        raise AssertionError(f"Unexpected 3D shapes: {raw.shape}, {identity.shape}")
    raw_rmse = float(np.sqrt(np.mean((raw - truth) ** 2)))
    if not np.isfinite(raw_rmse) or raw_rmse > args.maximum_raw_rmse:
        raise AssertionError(f"Raw 3D RMSE {raw_rmse} exceeds {args.maximum_raw_rmse}")
    expected_mapping = np.stack(
        [np.argsort(order) for order in instance_order], axis=0
    )
    mapping_mismatch_frames = int(
        np.count_nonzero(np.any(mapping != expected_mapping[None], axis=(1, 2)))
    )
    if mapping_mismatch_frames:
        raise AssertionError(f"Cross-view mapping mismatched in {mapping_mismatch_frames} frames")
    mean_reprojection = float(np.nanmean(errors))
    if mean_reprojection > 0.01:
        raise AssertionError(f"Unexpected reprojection error: {mean_reprojection}")

    mat_width = animal_count * keypoint_count * 3
    for suffix in ("raw3d", "rot3d", "id3d"):
        path = reconstruction_dir / f"synthetic-3x3x5-{suffix}.mat"
        values = np.asarray(loadmat(path)["coords3d"], dtype=np.float64)
        if values.shape != (frame_count, mat_width) or not np.isfinite(values).all():
            raise AssertionError(f"Invalid {suffix} MAT: {values.shape}")

    preflight = read_json(output / "stages" / "preflight" / "preflight_summary.json")
    sync = read_json(output / "stages" / "sync_check" / "sync_summary.json")
    quality = read_json(output / "stages" / "quality_report" / "quality_report.json")
    if preflight.get("camera_count") != camera_count or quality.get("success") is not True:
        raise AssertionError("Preflight/quality dimension validation failed")
    residual_lags = [int(item["residual_lag_frames"]) for item in sync["cameras"]]
    if residual_lags != [0, 0, 0]:
        raise AssertionError(f"Synthetic synchronization mismatch: {residual_lags}")

    social_dir = output / "stages" / "social_features"
    social_summary = read_json(social_dir / "social_features_summary.json")
    with np.load(social_dir / "social_features.npz") as payload:
        pairs = np.asarray(payload["animal_pairs"], dtype=np.int64)
        speed_shape = payload["speed"].shape
        distance_shape = payload["dist_body"].shape
        movement_shape = payload["selseg"].shape
    expected_pairs = np.asarray([[0, 1], [0, 2], [1, 2]], dtype=np.int64)
    if not np.array_equal(pairs, expected_pairs):
        raise AssertionError(pairs)
    if speed_shape != (frame_count, animal_count, keypoint_count):
        raise AssertionError(speed_shape)
    if distance_shape != (frame_count, 3 * keypoint_count):
        raise AssertionError(distance_shape)
    if movement_shape != (frame_count, 3 * keypoint_count):
        raise AssertionError(movement_shape)
    if social_summary.get("animal_pair_count") != 3:
        raise AssertionError(social_summary)

    l2 = read_json(output / "stages" / "behavior_l2_aca" / "l2_summary.json")
    behavior = read_json(output / "stages" / "behavior_map" / "behavior_summary.json")
    if l2.get("segment_dtak_device") != "cuda:0" or l2.get("success") is not True:
        raise AssertionError("ACA did not complete on cuda:0")
    if behavior.get("nan_count") != 0 or behavior.get("frame_count") != frame_count:
        raise AssertionError(behavior)
    for relative in behavior.get("output_files", []):
        path = output / "stages" / "behavior_map" / relative
        if not path.is_file() or path.stat().st_size == 0:
            raise AssertionError(f"Missing behavior output: {path}")

    result = {
        "success": True,
        "frame_count": frame_count,
        "camera_count": camera_count,
        "animal_count": animal_count,
        "keypoint_count": keypoint_count,
        "raw_3d_rmse": raw_rmse,
        "mean_reprojection_error_pixels": mean_reprojection,
        "mapping_mismatch_frames": mapping_mismatch_frames,
        "residual_lag_frames": residual_lags,
        "animal_pair_count": int(pairs.shape[0]),
        "aca_device": l2["segment_dtak_device"],
        "l2_segment_count": int(l2["union_segment_count"]),
        "behavior_cluster_count": int(behavior["cluster_count"]),
        "transition_edge_count": int(behavior["transition_edge_count"]),
    }
    validation_path = output / "synthetic_validation.json"
    temporary = validation_path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(result, indent=2), encoding="utf-8")
    temporary.replace(validation_path)
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
