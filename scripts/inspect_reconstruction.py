#!/usr/bin/env python3
"""Quantitatively inspect and visualize a multiview SBeA reconstruction."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.io import loadmat


EDGES = [
    (0, 1), (0, 2), (1, 3), (2, 3), (3, 12), (12, 13), (13, 14), (14, 15),
    (3, 4), (3, 5), (4, 8), (5, 9), (12, 6), (12, 7), (6, 10), (7, 11),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reconstruction-npz", type=Path, required=True)
    parser.add_argument("--pose-root", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--video-pattern", required=True)
    parser.add_argument("--official-id3d", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--top-k", type=int, default=6)
    parser.add_argument("--camera-matrix-order", default="3,0,1,2")
    return parser.parse_args()


def project(point: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    value = matrix @ np.r_[point, 1.0]
    return value[:2] / value[2]


def stats(values: np.ndarray) -> dict:
    finite = np.asarray(values)[np.isfinite(values)]
    return {
        "mean": float(finite.mean()),
        "median": float(np.median(finite)),
        "p95": float(np.percentile(finite, 95)),
        "maximum": float(finite.max()),
    }


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with np.load(args.reconstruction_npz, allow_pickle=True) as payload:
        raw = np.asarray(payload["raw_coords3d"], dtype=float)
        identity = np.asarray(payload["identity_coords3d"], dtype=float)
        errors = np.asarray(payload["reprojection_errors"], dtype=float)
        selected_errors = (
            np.asarray(payload["selected_reprojection_errors"], dtype=float)
            if "selected_reprojection_errors" in payload.files
            else errors
        )
        valid_mask = (
            np.asarray(payload["triangulation_valid_mask"], dtype=bool)
            if "triangulation_valid_mask" in payload.files
            else np.isfinite(errors)
        )
        inlier_mask = (
            np.asarray(payload["triangulation_inlier_mask"], dtype=bool)
            if "triangulation_inlier_mask" in payload.files
            else valid_mask
        )
        mapping = np.asarray(payload["selected_mapping"], dtype=int)
        candidate_errors = np.asarray(payload["candidate_mean_errors"], dtype=float)
    camera_points = []
    for camera in range(4):
        with np.load(args.pose_root / f"camera-{camera}" / "dlc_video_poses.npz") as payload:
            camera_points.append(np.asarray(payload["keypoints"], dtype=float))
    points2d = np.stack(camera_points)
    if points2d.shape[:4] != (4, raw.shape[0], 2, 16):
        raise RuntimeError(f"Pose/reconstruction shape mismatch: {points2d.shape} vs {raw.shape}")

    calibration = loadmat(args.calibration, squeeze_me=True, struct_as_record=False)["caliParams"]
    matrices = np.asarray(calibration.cam_mat_all, dtype=float)
    matrix_order = [int(value) for value in args.camera_matrix_order.split(",")]
    matrices = matrices[:, :, matrix_order]

    frame_errors = np.nanmean(selected_errors, axis=(1, 2, 3))
    all_valid_frame_errors = np.nanmean(errors, axis=(1, 2, 3))
    worst_frames = np.argsort(frame_errors)[::-1][: args.top_k]
    sorted_candidates = np.sort(candidate_errors, axis=1)
    mapping_margin = sorted_candidates[:, 1] - sorted_candidates[:, 0]
    point_jumps = np.linalg.norm(np.diff(identity, axis=0), axis=-1)
    frame_jumps = point_jumps.mean(axis=(1, 2))
    bone_lengths = np.concatenate(
        [np.linalg.norm(identity[:, :, first] - identity[:, :, second], axis=-1).reshape(-1) for first, second in EDGES]
    )

    official_summary = None
    if args.official_id3d is not None:
        official = np.asarray(loadmat(args.official_id3d)["coords3d"][: raw.shape[0]], dtype=float).reshape(raw.shape)
        distances = np.linalg.norm(identity - official, axis=-1)
        official_bones = np.concatenate(
            [np.linalg.norm(official[:, :, first] - official[:, :, second], axis=-1).reshape(-1) for first, second in EDGES]
        )
        official_summary = {
            "point_distance": stats(distances),
            "bone_length": stats(official_bones),
            "per_frame_mean_point_distance_worst": [
                {"frame": int(index), "mean_point_distance": float(distances[index].mean())}
                for index in np.argsort(distances.mean(axis=(1, 2)))[::-1][: args.top_k]
            ],
        }

    colors = [(40, 60, 255), (255, 160, 30)]
    for frame_index in worst_frames:
        panels = []
        for camera in range(4):
            capture = cv2.VideoCapture(args.video_pattern.format(camera=camera))
            capture.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
            ok, frame = capture.read()
            capture.release()
            if not ok:
                raise RuntimeError(f"Cannot read camera {camera} frame {frame_index}")
            for animal in range(2):
                instance = int(mapping[frame_index, camera, animal])
                for keypoint in range(16):
                    measured = tuple(np.rint(points2d[camera, frame_index, instance, keypoint, :2]).astype(int))
                    reprojection = tuple(np.rint(project(raw[frame_index, animal, keypoint], matrices[:, :, camera])).astype(int))
                    cv2.circle(frame, measured, 3, colors[animal], -1)
                    cv2.drawMarker(frame, reprojection, colors[animal], cv2.MARKER_CROSS, 8, 1)
            cv2.putText(
                frame,
                f"frame {frame_index} cam {camera}, mean={frame_errors[frame_index]:.1f}px",
                (15, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (0, 255, 255),
                2,
            )
            panels.append(cv2.resize(frame, (644, 482), interpolation=cv2.INTER_AREA))
        montage = np.concatenate(
            [np.concatenate(panels[:2], axis=1), np.concatenate(panels[2:], axis=1)], axis=0
        )
        target = args.output_dir / f"worst_frame_{frame_index:04d}_reprojection.png"
        if not cv2.imwrite(str(target), montage):
            raise RuntimeError(f"Cannot write {target}")

    summary = {
        "frame_count": int(raw.shape[0]),
        "reprojection_error_pixels": stats(selected_errors),
        "per_frame_mean_reprojection": stats(frame_errors),
        "all_valid_view_reprojection_error_pixels": stats(errors),
        "all_valid_view_per_frame_mean_reprojection": stats(all_valid_frame_errors),
        "valid_observation_count": int(valid_mask.sum()),
        "selected_inlier_observation_count": int(inlier_mask.sum()),
        "excluded_observation_count": int(np.count_nonzero(valid_mask & ~inlier_mask)),
        "mean_valid_views_per_point": float(valid_mask.sum(axis=-1).mean()),
        "mean_selected_views_per_point": float(inlier_mask.sum(axis=-1).mean()),
        "worst_reprojection_frames": [
            {
                "frame": int(index),
                "mean_error_pixels": float(frame_errors[index]),
                "mapping_margin_pixels": float(mapping_margin[index]),
            }
            for index in worst_frames
        ],
        "worst_all_valid_view_reprojection_frames": [
            {
                "frame": int(index),
                "mean_error_pixels": float(all_valid_frame_errors[index]),
                "mapping_margin_pixels": float(mapping_margin[index]),
            }
            for index in np.argsort(all_valid_frame_errors)[::-1][: args.top_k]
        ],
        "mapping_margin_pixels": stats(mapping_margin),
        "temporal_point_jump": stats(point_jumps),
        "per_frame_mean_temporal_jump": stats(frame_jumps),
        "worst_temporal_jump_frames": [
            {"to_frame": int(index + 1), "mean_point_jump": float(frame_jumps[index])}
            for index in np.argsort(frame_jumps)[::-1][: args.top_k]
        ],
        "reconstructed_bone_length": stats(bone_lengths),
        "official_comparison": official_summary,
        "visualized_worst_frames": [int(value) for value in worst_frames],
        "overlay_legend": "colored dot=predicted 2D keypoint; same-color cross=3D reprojection",
    }
    target = args.output_dir / "reconstruction_diagnostics.json"
    target.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
