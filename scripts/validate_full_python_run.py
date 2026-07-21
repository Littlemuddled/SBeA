#!/usr/bin/env python3
"""Independent upstream acceptance checks for a unified full Python SBeA run."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.io import loadmat


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sbea_linux.config import load_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--expected-frames", type=int, required=True)
    parser.add_argument("--expected-triangulation-mode", required=True)
    parser.add_argument("--expected-device", default="cuda:0")
    parser.add_argument("--maximum-mat-npz-error", type=float, default=1e-9)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def read_json(path: Path) -> dict:
    if not path.is_file() or path.stat().st_size == 0:
        raise AssertionError(f"Missing or empty JSON: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise AssertionError(f"JSON root is not a mapping: {path}")
    return payload


def require_finite(name: str, value: np.ndarray) -> None:
    if not np.all(np.isfinite(value)):
        raise AssertionError(f"{name} contains non-finite values")


def mat_coordinates(path: Path) -> np.ndarray:
    if not path.is_file() or path.stat().st_size == 0:
        raise AssertionError(f"Missing or empty MAT: {path}")
    payload = loadmat(path)
    if "coords3d" not in payload:
        raise AssertionError(f"MAT lacks coords3d: {path}")
    return np.asarray(payload["coords3d"], dtype=np.float64)


def compare_mat(name: str, path: Path, value: np.ndarray, tolerance: float) -> float:
    actual = mat_coordinates(path)
    expected = np.asarray(value, dtype=np.float64).reshape(value.shape[0], -1)
    if actual.shape != expected.shape:
        raise AssertionError(f"{name} shape {actual.shape} != {expected.shape}")
    error = float(np.max(np.abs(actual - expected)))
    if error > tolerance:
        raise AssertionError(f"{name} MAT/NPZ error {error} > {tolerance}")
    return error


def validate_segmentation(root: Path, camera_names: list[str], frames: int, animals: int) -> None:
    for camera in camera_names:
        directory = root / camera
        raw = list(directory.glob("*-rawresult.json"))
        corrected = list(directory.glob("*-correctedresult.json"))
        if len(raw) != 1 or len(corrected) != 1:
            raise AssertionError(f"{camera} segmentation files are ambiguous: {raw}, {corrected}")
        for path in (raw[0], corrected[0]):
            payload = read_json(path)
            if int(payload.get("frame_count", -1)) != frames:
                raise AssertionError(f"{path} frame_count mismatch")
            annotations = payload.get("annotations")
            if not isinstance(annotations, list) or len(annotations) != 1:
                raise AssertionError(f"{path} annotations malformed")
            segmentations = annotations[0].get("segmentations")
            if not isinstance(segmentations, list) or len(segmentations) != frames:
                raise AssertionError(f"{path} segmentation frame count mismatch")
            if any(not isinstance(row, list) or len(row) != animals for row in segmentations):
                raise AssertionError(f"{path} per-frame instance count mismatch")
            if any(not mask.get("counts") for row in segmentations for mask in row):
                raise AssertionError(f"{path} contains an empty RLE")


def validate_pose(root: Path, camera_names: list[str], shape: tuple[int, ...]) -> None:
    for camera in camera_names:
        path = root / camera / "dlc_video_poses.npz"
        with np.load(path, allow_pickle=True) as payload:
            keypoints = np.asarray(payload["keypoints"], dtype=np.float64)
        if keypoints.shape != shape:
            raise AssertionError(f"{camera} pose shape {keypoints.shape} != {shape}")
        require_finite(f"{camera} pose", keypoints)


def main() -> int:
    args = parse_args()
    config = load_config(args.config, check_inputs=True)
    raw_config = config.raw
    output = args.output_dir.resolve()
    frames = args.expected_frames
    cameras = [str(item["name"]) for item in config.cameras]
    camera_count = len(cameras)
    animals = int(raw_config["dataset"]["animal_count"])
    keypoints = len(config.keypoints)
    stem = str(raw_config["dataset"]["output_stem"])
    stages = list(raw_config["pipeline"]["stages"])
    manifest = read_json(output / "manifest.json")
    configured_external_keys = sorted(
        key for key, value in raw_config.get("inputs", {}).items()
        if value is not None
    )
    fingerprints = manifest.get("external_input_fingerprints")
    if (
        manifest.get("schema_version") != 3
        or not isinstance(fingerprints, dict)
        or sorted(fingerprints) != configured_external_keys
        or len(str(manifest.get("external_input_fingerprint_sha256", ""))) != 64
    ):
        raise AssertionError("Manifest external-input fingerprint contract mismatch")
    for record in fingerprints.values():
        consumed = record.get("consumed_files", [record])
        if not consumed or any(
            len(str(item.get("sha256", ""))) != 64 or int(item.get("size_bytes", 0)) <= 0
            for item in consumed
        ):
            raise AssertionError("Manifest contains an invalid consumed-file fingerprint")
    for stage in stages:
        status = read_json(output / "stages" / stage / "status.json")
        if status.get("success") is not True:
            raise AssertionError(f"Stage did not succeed: {stage}")

    inputs = raw_config["inputs"]
    # 外部输入模式读取配置根目录；内部模型模式由pipeline把结果写到自己的stage目录。
    segmentation_root = Path(
        inputs.get("segmentation_root") or output / "stages" / "segmentation"
    )
    pose_root = Path(inputs.get("pose_root") or output / "stages" / "pose2d")
    validate_segmentation(segmentation_root, cameras, frames, animals)
    validate_pose(pose_root, cameras, (frames, animals, keypoints, 3))

    preflight = read_json(output / "stages" / "preflight" / "preflight_summary.json")
    if preflight.get("success") is not True or preflight.get("camera_count") != camera_count:
        raise AssertionError("Preflight summary mismatch")
    sync = read_json(output / "stages" / "sync_check" / "sync_summary.json")
    sync_cameras = sync.get("cameras")
    if (
        sync.get("success") is not True
        or not isinstance(sync_cameras, list)
        or len(sync_cameras) != camera_count
        or [item.get("name") for item in sync_cameras] != cameras
        or sync.get("confident_mismatch_cameras")
    ):
        raise AssertionError("Synchronization summary mismatch")

    reconstruction_root = output / "stages" / "reconstruction"
    reconstruction_path = reconstruction_root / f"{stem}-reconstruction.npz"
    with np.load(reconstruction_path, allow_pickle=True) as payload:
        reconstruction = {name: np.asarray(payload[name]) for name in payload.files}
    coordinate_shape = (frames, animals, keypoints, 3)
    for name in ("raw_coords3d", "rotated_coords3d", "identity_coords3d"):
        if reconstruction[name].shape != coordinate_shape:
            raise AssertionError(f"{name} shape mismatch: {reconstruction[name].shape}")
        require_finite(name, reconstruction[name])
    expected_mapping_shape = (frames, camera_count, animals)
    if reconstruction["selected_mapping"].shape != expected_mapping_shape:
        raise AssertionError("selected_mapping shape mismatch")
    if reconstruction["reprojection_errors"].shape != (
        frames, animals, keypoints, camera_count
    ):
        raise AssertionError("reprojection error shape mismatch")
    reconstruction_summary = read_json(
        reconstruction_root / f"{stem}-reconstruction-summary.json"
    )
    if reconstruction_summary.get("triangulation_mode") != args.expected_triangulation_mode:
        raise AssertionError("Triangulation mode mismatch")
    mat_errors = {
        "raw3d": compare_mat(
            "raw3d", reconstruction_root / f"{stem}-raw3d.mat",
            reconstruction["raw_coords3d"], args.maximum_mat_npz_error,
        ),
        "rot3d": compare_mat(
            "rot3d", reconstruction_root / f"{stem}-rot3d.mat",
            reconstruction["rotated_coords3d"], args.maximum_mat_npz_error,
        ),
        "reconstruction_id3d": compare_mat(
            "reconstruction id3d", reconstruction_root / f"{stem}-id3d.mat",
            reconstruction["identity_coords3d"], args.maximum_mat_npz_error,
        ),
    }

    identity_root = output / "stages" / "identity"
    with np.load(identity_root / "identity_predictions.npz", allow_pickle=True) as payload:
        probabilities = np.asarray(payload["probabilities"], dtype=np.float64)
        corrected = np.asarray(payload["corrected_ids"], dtype=object).astype(str)
        identity_coordinates = np.asarray(payload["identity_coords3d"], dtype=np.float64)
    if probabilities.shape[:2] != (frames, animals) or identity_coordinates.shape != coordinate_shape:
        raise AssertionError("Identity output shape mismatch")
    require_finite("identity probabilities", probabilities)
    require_finite("identity coordinates", identity_coordinates)
    expected_ids = set(map(str, raw_config["dataset"]["animal_ids"]))
    if any(set(row.tolist()) != expected_ids for row in corrected):
        raise AssertionError("Corrected identities are not bijective")
    identity_summary = read_json(identity_root / "identity_summary.json")
    if identity_summary.get("device") != args.expected_device or not identity_summary.get("gpu"):
        raise AssertionError("Identity stage lacks GPU evidence")
    identity_mat = identity_root / f"{stem}-model-id3d.mat"
    mat_errors["model_id3d"] = compare_mat(
        "model id3d", identity_mat, identity_coordinates, args.maximum_mat_npz_error
    )
    mat_errors["standard_identity_id3d"] = compare_mat(
        "standard identity id3d",
        identity_root / f"{stem}-id3d.mat",
        identity_coordinates,
        args.maximum_mat_npz_error,
    )
    for csv_name in ("predid.csv", "corrpredid.csv", "allclass-predid.csv"):
        path = identity_root / csv_name
        with path.open(newline="", encoding="utf-8-sig") as handle:
            row_count = sum(1 for _ in csv.reader(handle))
        if row_count != frames + 1:
            raise AssertionError(f"{csv_name} row count {row_count} != {frames + 1}")

    quality = read_json(output / "stages" / "quality_report" / "quality_report.json")
    if quality.get("success") is not True or quality.get("failures"):
        raise AssertionError("Quality report contains failures")
    if quality.get("identity_nonfinite_count") != 0:
        raise AssertionError("Identity coordinates contain non-finite values")
    for filename in quality.get("output_files", []):
        path = output / "stages" / "quality_report" / filename
        if not path.is_file() or path.stat().st_size == 0:
            raise AssertionError(f"Missing quality artifact: {path}")

    aca = read_json(output / "stages" / "behavior_l2_aca" / "l2_summary.json")
    if aca.get("success") is not True or aca.get("segment_dtak_device") != args.expected_device:
        raise AssertionError("Behavior ACA lacks successful GPU evidence")
    behavior = read_json(output / "stages" / "behavior_map" / "behavior_summary.json")
    for filename in behavior.get("output_files", []):
        path = output / "stages" / "behavior_map" / filename
        if not path.is_file() or path.stat().st_size == 0:
            raise AssertionError(f"Missing behavior artifact: {path}")

    summary = {
        "success": True,
        "frame_count": frames,
        "camera_count": camera_count,
        "animal_count": animals,
        "keypoint_count": keypoints,
        "stage_count": len(stages),
        "manifest_schema_version": manifest["schema_version"],
        "external_input_fingerprint_sha256": manifest[
            "external_input_fingerprint_sha256"
        ],
        "external_input_keys": configured_external_keys,
        "triangulation_mode": reconstruction_summary["triangulation_mode"],
        "mean_reprojection_error_pixels": quality["reprojection_error_pixels"]["mean"],
        "p95_reprojection_error_pixels": quality["reprojection_error_pixels"]["p95"],
        "maximum_point_jump": quality["temporal_point_jump"]["maximum"],
        "identity_switch_frame_count": len(quality["identity_switch_frames"]),
        "identity_device": identity_summary["device"],
        "identity_gpu": identity_summary["gpu"],
        "identity_peak_gpu_memory_bytes": identity_summary["peak_gpu_memory_bytes"],
        "aca_device": aca["segment_dtak_device"],
        "l2_segment_count": aca["union_segment_count"],
        "behavior_cluster_count": behavior["cluster_count"],
        "transition_edge_count": behavior["transition_edge_count"],
        "mat_npz_maximum_absolute_errors": mat_errors,
        "external_segmentation_root": str(segmentation_root),
        "external_pose_root": str(pose_root),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(args.output)
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
