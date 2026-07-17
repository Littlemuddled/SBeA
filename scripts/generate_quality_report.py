#!/usr/bin/env python3
"""Generate strict numerical and visual QA for a configured SBeA reconstruction."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sbea_linux.calibration import load_calibration
from sbea_linux.config import load_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--reconstruction-npz", type=Path, required=True)
    parser.add_argument("--pose-root", type=Path, required=True)
    parser.add_argument("--identity-npz", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def finite_stats(values: np.ndarray) -> dict[str, float | int]:
    array = np.asarray(values, dtype=np.float64)
    finite = array[np.isfinite(array)]
    if finite.size == 0:
        raise RuntimeError("Cannot summarize an array with no finite values")
    return {
        "count": int(finite.size),
        "mean": float(finite.mean()),
        "median": float(np.median(finite)),
        "p95": float(np.percentile(finite, 95)),
        "maximum": float(finite.max()),
    }


def atomic_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def save_figure(figure: plt.Figure, path: Path) -> None:
    temporary = path.with_suffix(".tmp" + path.suffix)
    figure.savefig(temporary, dpi=150, bbox_inches="tight")
    plt.close(figure)
    temporary.replace(path)


def equal_3d_axes(axis: plt.Axes, values: np.ndarray) -> None:
    flat = values.reshape(-1, 3)
    lower = flat.min(axis=0)
    upper = flat.max(axis=0)
    center = (lower + upper) / 2
    radius = max(float((upper - lower).max()) / 2, 1.0)
    axis.set_xlim(center[0] - radius, center[0] + radius)
    axis.set_ylim(center[1] - radius, center[1] + radius)
    axis.set_zlim(center[2] - radius, center[2] + radius)


def load_pose_arrays(root: Path, camera_names: list[str]) -> np.ndarray:
    arrays = []
    expected_names = None
    for camera_name in camera_names:
        path = root / camera_name / "dlc_video_poses.npz"
        with np.load(path, allow_pickle=True) as payload:
            points = np.asarray(payload["keypoints"], dtype=np.float64)
            names = np.asarray(payload["keypoint_names"], dtype=object).astype(str).tolist()
        if points.ndim != 4 or points.shape[-1] != 3 or not np.isfinite(points).all():
            raise RuntimeError(f"Invalid pose array: {path} {points.shape}")
        if expected_names is None:
            expected_names = names
        elif names != expected_names:
            raise RuntimeError(f"Keypoint names differ across cameras: {path}")
        arrays.append(points)
    shapes = {value.shape for value in arrays}
    if len(shapes) != 1:
        raise RuntimeError(f"Camera pose shapes differ: {sorted(shapes)}")
    return np.stack(arrays)


def draw_reprojection_montage(
    frame_index: int,
    config,
    pose: np.ndarray,
    raw: np.ndarray,
    mapping: np.ndarray,
    calibration,
    frame_error: float,
    target: Path,
) -> None:
    colors = [(40, 60, 255), (255, 160, 30), (50, 210, 80), (220, 80, 220)]
    panels = []
    dataset_start = int(config.raw["dataset"].get("frame_start", 0))
    for camera_index, camera in enumerate(config.cameras):
        source_frame = dataset_start + int(camera.get("sync_offset_frames", 0)) + frame_index
        capture = cv2.VideoCapture(str(camera["video"]))
        capture.set(cv2.CAP_PROP_POS_FRAMES, source_frame)
        ok, frame = capture.read()
        capture.release()
        if not ok or frame is None:
            raise RuntimeError(
                f"Cannot decode quality overlay frame {source_frame} for {camera['name']}"
            )
        for animal in range(raw.shape[1]):
            color = colors[animal % len(colors)]
            instance = int(mapping[frame_index, camera_index, animal])
            for keypoint in range(raw.shape[2]):
                measured = pose[camera_index, frame_index, instance, keypoint, :2]
                projected = calibration.project_point(
                    raw[frame_index, animal, keypoint], camera_index
                )
                if np.isfinite(measured).all():
                    cv2.circle(frame, tuple(np.rint(measured).astype(int)), 3, color, -1)
                if np.isfinite(projected).all():
                    cv2.drawMarker(
                        frame, tuple(np.rint(projected).astype(int)), color,
                        cv2.MARKER_CROSS, 9, 1,
                    )
        cv2.putText(
            frame,
            f"{camera['name']} src={source_frame} mean={frame_error:.2f}px",
            (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2,
        )
        panels.append(cv2.resize(frame, (480, 360), interpolation=cv2.INTER_AREA))
    columns = int(math.ceil(math.sqrt(len(panels))))
    rows = int(math.ceil(len(panels) / columns))
    blank = np.zeros_like(panels[0])
    padded = panels + [blank] * (rows * columns - len(panels))
    montage = np.concatenate([
        np.concatenate(padded[row * columns : (row + 1) * columns], axis=1)
        for row in range(rows)
    ], axis=0)
    temporary = target.with_suffix(".tmp" + target.suffix)
    if not cv2.imwrite(str(temporary), montage):
        raise RuntimeError(f"Cannot write reprojection montage: {temporary}")
    temporary.replace(target)


def main() -> int:
    args = parse_args()
    config = load_config(args.config, check_inputs=True)
    quality = config.raw.get("quality", {})
    expected_frames = None
    start = int(config.raw["dataset"].get("frame_start", 0))
    stop = config.raw["dataset"].get("frame_stop")
    if stop is not None:
        expected_frames = int(stop) - start
    animal_count = int(config.raw["dataset"]["animal_count"])
    keypoint_count = len(config.keypoints)
    camera_count = len(config.cameras)

    with np.load(args.reconstruction_npz, allow_pickle=True) as payload:
        raw = np.asarray(payload["raw_coords3d"], dtype=np.float64)
        reconstruction_identity = np.asarray(payload["identity_coords3d"], dtype=np.float64)
        errors = np.asarray(payload["reprojection_errors"], dtype=np.float64)
        selected_errors = np.asarray(
            payload["selected_reprojection_errors"], dtype=np.float64
        ) if "selected_reprojection_errors" in payload.files else errors
        valid_mask = np.asarray(
            payload["triangulation_valid_mask"], dtype=bool
        ) if "triangulation_valid_mask" in payload.files else np.isfinite(errors)
        inlier_mask = np.asarray(
            payload["triangulation_inlier_mask"], dtype=bool
        ) if "triangulation_inlier_mask" in payload.files else valid_mask
        mapping = np.asarray(payload["selected_mapping"], dtype=np.int64)
        candidate_errors = np.asarray(payload["candidate_mean_errors"], dtype=np.float64)
    expected_3d_shape = (raw.shape[0], animal_count, keypoint_count, 3)
    if raw.shape != expected_3d_shape or reconstruction_identity.shape != expected_3d_shape:
        raise RuntimeError(
            f"Reconstruction shape mismatch: raw={raw.shape}, expected={expected_3d_shape}"
        )
    if errors.shape != (raw.shape[0], animal_count, keypoint_count, camera_count):
        raise RuntimeError(f"Unexpected reprojection error shape: {errors.shape}")
    if mapping.shape != (raw.shape[0], camera_count, animal_count):
        raise RuntimeError(f"Unexpected selected mapping shape: {mapping.shape}")

    identity_ids = None
    identity = reconstruction_identity
    if args.identity_npz is not None:
        with np.load(args.identity_npz, allow_pickle=True) as payload:
            identity = np.asarray(payload["identity_coords3d"], dtype=np.float64)
            identity_ids = np.asarray(payload["corrected_ids"], dtype=object).astype(str)
        if identity.shape != expected_3d_shape:
            raise RuntimeError(f"Identity-stage coordinate shape mismatch: {identity.shape}")
        if identity_ids.shape != (raw.shape[0], animal_count):
            raise RuntimeError(f"Corrected identity shape mismatch: {identity_ids.shape}")

    pose = load_pose_arrays(args.pose_root, [str(camera["name"]) for camera in config.cameras])
    if pose.shape[:1] != (camera_count,) or pose.shape[1] < raw.shape[0]:
        raise RuntimeError(f"Pose/reconstruction frame mismatch: {pose.shape} vs {raw.shape}")
    pose = pose[:, : raw.shape[0]]
    calibration_config = config.raw["calibration"]
    calibration = load_calibration(
        Path(calibration_config["path"]), str(calibration_config["format"]),
        [int(camera["calibration_index"]) for camera in config.cameras],
        use_distortion=bool(calibration_config["use_distortion"]),
    )

    failures = []
    warnings = []
    if expected_frames is not None and raw.shape[0] != expected_frames:
        failures.append(f"frame_count={raw.shape[0]} expected={expected_frames}")
    coordinate_nonfinite = int(np.count_nonzero(~np.isfinite(identity)))
    coordinate_nan_fraction = float(np.count_nonzero(np.isnan(identity)) / identity.size)
    if coordinate_nan_fraction > float(quality.get("max_nan_fraction", 0.0)):
        failures.append(
            f"identity NaN fraction {coordinate_nan_fraction} exceeds "
            f"{quality.get('max_nan_fraction', 0.0)}"
        )
    if coordinate_nonfinite:
        failures.append(f"identity coordinates contain {coordinate_nonfinite} non-finite values")
    frame_errors = np.nanmean(selected_errors, axis=(1, 2, 3))
    reprojection = finite_stats(selected_errors)
    max_mean = float(quality.get(
        "max_mean_reprojection_px",
        config.raw.get("inference", {}).get("max_mean_reprojection_px", 100.0),
    ))
    max_p95 = float(quality.get("max_p95_reprojection_px", 150.0))
    max_frame_mean = float(quality.get("max_frame_mean_reprojection_px", 150.0))
    max_camera_p95 = float(quality.get("max_camera_p95_reprojection_px", 300.0))
    if reprojection["mean"] > max_mean:
        failures.append(f"mean reprojection {reprojection['mean']:.3f}px exceeds {max_mean}")
    if reprojection["p95"] > max_p95:
        failures.append(f"p95 reprojection {reprojection['p95']:.3f}px exceeds {max_p95}")
    if float(frame_errors.max()) > max_frame_mean:
        failures.append(
            f"maximum frame mean reprojection {frame_errors.max():.3f}px exceeds {max_frame_mean}"
        )
    per_camera_reprojection = [
        finite_stats(selected_errors[..., camera]) for camera in range(camera_count)
    ]
    for camera, statistics in zip(config.cameras, per_camera_reprojection):
        if statistics["p95"] > max_camera_p95:
            failures.append(
                f"{camera['name']} p95 reprojection {statistics['p95']:.3f}px "
                f"exceeds {max_camera_p95}"
            )
    camera_warning = calibration_config.get("reprojection_warning_px")
    if camera_warning is not None:
        for camera, statistics in zip(config.cameras, per_camera_reprojection):
            if statistics["p95"] > float(camera_warning):
                warnings.append(
                    f"{camera['name']} p95 reprojection {statistics['p95']:.3f}px "
                    f"exceeds warning {float(camera_warning):.3f}px"
                )
    identity_switch_frames = []
    if identity_ids is not None:
        expected_ids = set(map(str, config.raw["dataset"]["animal_ids"]))
        non_bijective = [
            index for index, row in enumerate(identity_ids)
            if set(row.tolist()) != expected_ids
        ]
        if non_bijective:
            failures.append(f"non-bijective corrected identities at {len(non_bijective)} frames")
        identity_switch_frames = (
            np.flatnonzero(np.any(identity_ids[1:] != identity_ids[:-1], axis=1)) + 1
        ).tolist()
        maximum_switches = quality.get("maximum_identity_switch_frames")
        if maximum_switches is not None and len(identity_switch_frames) > int(maximum_switches):
            failures.append(
                f"identity switch frames {len(identity_switch_frames)} exceeds {maximum_switches}"
            )
    else:
        warnings.append("No identity-stage NPZ supplied; identity bijection was not checked")

    mapping_switch_frames = (
        np.flatnonzero(np.any(mapping[1:] != mapping[:-1], axis=(1, 2))) + 1
    ).tolist()
    point_jumps = np.linalg.norm(np.diff(identity, axis=0), axis=3)
    skeleton_indices = [
        (config.keypoints.index(first), config.keypoints.index(second))
        for first, second in config.raw["pose"]["skeleton"]
    ]
    bone_lengths = np.concatenate([
        np.linalg.norm(identity[:, :, first] - identity[:, :, second], axis=2).reshape(-1)
        for first, second in skeleton_indices
    ]) if skeleton_indices else np.empty(0)
    point_jump_statistics = finite_stats(point_jumps) if point_jumps.size else None
    bone_length_statistics = finite_stats(bone_lengths) if bone_lengths.size else None
    maximum_point_jump = quality.get("maximum_point_jump")
    maximum_bone_length = quality.get("maximum_bone_length")
    if (
        maximum_point_jump is not None
        and point_jump_statistics is not None
        and point_jump_statistics["maximum"] > float(maximum_point_jump)
    ):
        failures.append(
            f"maximum point jump {point_jump_statistics['maximum']:.3f} exceeds "
            f"{float(maximum_point_jump)}"
        )
    if (
        maximum_bone_length is not None
        and bone_length_statistics is not None
        and bone_length_statistics["maximum"] > float(maximum_bone_length)
    ):
        failures.append(
            f"maximum bone length {bone_length_statistics['maximum']:.3f} exceeds "
            f"{float(maximum_bone_length)}"
        )
    sorted_candidates = np.sort(candidate_errors, axis=1)
    mapping_margin = (
        sorted_candidates[:, 1] - sorted_candidates[:, 0]
        if sorted_candidates.shape[1] >= 2 else np.full(raw.shape[0], np.nan)
    )
    top_k = min(int(quality.get("top_k_reprojection_frames", 4)), raw.shape[0])
    worst_frames = np.argsort(frame_errors)[::-1][:top_k]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_files = []
    figure, axes = plt.subplots(2, 1, figsize=(10, 7), constrained_layout=True)
    axes[0].plot(np.arange(raw.shape[0]), frame_errors, linewidth=1)
    axes[0].axhline(
        max_frame_mean, color="orange", linestyle="--", label="frame-mean threshold"
    )
    axes[0].set(xlabel="frame", ylabel="mean reprojection (px)", title="Per-frame reprojection")
    axes[0].legend()
    finite_errors = selected_errors[np.isfinite(selected_errors)]
    axes[1].hist(finite_errors, bins=50)
    axes[1].axvline(max_p95, color="red", linestyle="--", label="p95 threshold")
    axes[1].set(xlabel="reprojection error (px)", ylabel="observations", title="Selected-view errors")
    axes[1].legend()
    error_plot = args.output_dir / "reprojection_diagnostics.png"
    save_figure(figure, error_plot)
    output_files.append(error_plot.name)

    ground_axis = str(config.raw.get("arena", {}).get("ground_axis", "z"))
    ground_index = {"x": 0, "y": 1, "z": 2}[ground_axis]
    plane_indices = [index for index in range(3) if index != ground_index]
    centers = identity.mean(axis=2)
    figure, axis = plt.subplots(figsize=(8, 7), constrained_layout=True)
    for animal in range(animal_count):
        axis.plot(
            centers[:, animal, plane_indices[0]],
            centers[:, animal, plane_indices[1]],
            linewidth=1, label=str(config.raw["dataset"]["animal_ids"][animal]),
        )
        axis.scatter(
            centers[0, animal, plane_indices[0]], centers[0, animal, plane_indices[1]],
            s=30, marker="o",
        )
    axis.set_aspect("equal", adjustable="box")
    axis.set(
        xlabel="xyz"[plane_indices[0]], ylabel="xyz"[plane_indices[1]],
        title=f"Identity trajectories on {ground_axis.upper()} ground plane",
    )
    axis.legend()
    trajectory_plot = args.output_dir / "trajectory_top_view.png"
    save_figure(figure, trajectory_plot)
    output_files.append(trajectory_plot.name)

    preview_frames = sorted(set(
        np.linspace(0, raw.shape[0] - 1, min(4, raw.shape[0]), dtype=int).tolist()
    ))
    figure = plt.figure(figsize=(4 * len(preview_frames), 4), constrained_layout=True)
    for panel, frame_index in enumerate(preview_frames, start=1):
        axis = figure.add_subplot(1, len(preview_frames), panel, projection="3d")
        for animal in range(animal_count):
            points = identity[frame_index, animal]
            color = f"C{animal % 10}"
            axis.scatter(points[:, 0], points[:, 1], points[:, 2], s=12, color=color)
            for first, second in skeleton_indices:
                axis.plot(*points[[first, second]].T, linewidth=1, color=color)
        equal_3d_axes(axis, identity[frame_index])
        axis.set_title(f"frame {frame_index}")
        axis.set_xlabel("X")
        axis.set_ylabel("Y")
        axis.set_zlabel("Z")
    skeleton_plot = args.output_dir / "skeleton_preview.png"
    save_figure(figure, skeleton_plot)
    output_files.append(skeleton_plot.name)

    for frame_index in worst_frames:
        overlay = args.output_dir / f"reprojection_frame_{int(frame_index):06d}.png"
        draw_reprojection_montage(
            int(frame_index), config, pose, raw, mapping, calibration,
            float(frame_errors[frame_index]), overlay,
        )
        output_files.append(overlay.name)

    report_path = args.output_dir / "quality_report.json"
    output_files.append(report_path.name)
    report = {
        "success": len(failures) == 0,
        "config": str(config.path),
        "frame_count": int(raw.shape[0]),
        "camera_count": camera_count,
        "animal_count": animal_count,
        "keypoint_count": keypoint_count,
        "identity_coordinate_shape": list(identity.shape),
        "identity_nonfinite_count": coordinate_nonfinite,
        "identity_nan_fraction": coordinate_nan_fraction,
        "reprojection_error_pixels": reprojection,
        "per_camera_reprojection_error_pixels": per_camera_reprojection,
        "per_frame_mean_reprojection_error_pixels": finite_stats(frame_errors),
        "thresholds": {
            "max_nan_fraction": float(quality.get("max_nan_fraction", 0.0)),
            "max_mean_reprojection_px": max_mean,
            "max_p95_reprojection_px": max_p95,
            "max_frame_mean_reprojection_px": max_frame_mean,
            "max_camera_p95_reprojection_px": max_camera_p95,
            "maximum_identity_switch_frames": quality.get("maximum_identity_switch_frames"),
            "maximum_point_jump": maximum_point_jump,
            "maximum_bone_length": maximum_bone_length,
        },
        "identity_switch_frames": identity_switch_frames,
        "mapping_switch_frames": mapping_switch_frames,
        "temporal_point_jump": point_jump_statistics,
        "bone_length": bone_length_statistics,
        "valid_observation_count": int(valid_mask.sum()),
        "selected_inlier_observation_count": int(inlier_mask.sum()),
        "excluded_observation_count": int(np.count_nonzero(valid_mask & ~inlier_mask)),
        "mean_valid_views_per_point": float(valid_mask.sum(axis=-1).mean()),
        "mean_selected_views_per_point": float(inlier_mask.sum(axis=-1).mean()),
        "mapping_margin_pixels": finite_stats(mapping_margin),
        "worst_reprojection_frames": [
            {"frame": int(index), "mean_error_pixels": float(frame_errors[index])}
            for index in worst_frames
        ],
        "failures": failures,
        "warnings": warnings,
        "output_files": output_files,
    }
    atomic_json(report_path, report)
    for relative in output_files:
        path = args.output_dir / relative
        if not path.is_file() or path.stat().st_size == 0:
            raise RuntimeError(f"Quality report produced an empty output: {path}")
    print(json.dumps(report, ensure_ascii=False))
    if failures and bool(quality.get("fail_on_threshold", True)):
        raise RuntimeError("Quality thresholds failed: " + "; ".join(failures))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
