#!/usr/bin/env python3
"""Create a deterministic non-official fixture for configurable pipeline regression."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import yaml


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--frame-count", type=int, default=60)
    parser.add_argument("--segmentation-checkpoint", type=Path, required=True)
    parser.add_argument("--pose-checkpoint-prefix", type=Path, required=True)
    parser.add_argument("--identity-checkpoint", type=Path, required=True)
    return parser.parse_args()


def project(points: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    homogeneous = np.concatenate(
        [points, np.ones(points.shape[:-1] + (1,), dtype=np.float64)], axis=-1
    )
    pixels = homogeneous @ matrix.T
    return pixels[..., :2] / pixels[..., 2:3]


def main() -> int:
    args = parse_args()
    if args.frame_count < 30:
        raise ValueError("frame-count must be at least 30")
    for checkpoint in (args.segmentation_checkpoint, args.identity_checkpoint):
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
    if not Path(str(args.pose_checkpoint_prefix) + ".meta").is_file():
        raise FileNotFoundError(str(args.pose_checkpoint_prefix) + ".meta")

    root = args.root.resolve()
    data_root = root / "data"
    output_root = root / "outputs"
    cache_root = root / "cache"
    data_root.mkdir(parents=True, exist_ok=True)
    output_root.mkdir(parents=True, exist_ok=True)
    cache_root.mkdir(parents=True, exist_ok=True)

    frame_count = args.frame_count
    fps = 25.0
    width, height = 320, 240
    camera_names = ["view_a", "view_b", "view_c"]
    animal_ids = ["mouse_red", "mouse_green", "mouse_blue"]
    keypoint_names = ["center", "upper", "paw_left", "paw_right", "tail_base"]
    skeleton = [
        ["center", "upper"], ["center", "paw_left"],
        ["center", "paw_right"], ["center", "tail_base"],
    ]
    intrinsic = np.asarray(
        [[240.0, 0.0, width / 2], [0.0, 240.0, height / 2], [0.0, 0.0, 1.0]]
    )
    translations = np.asarray(
        [[0.0, 0.0, 0.0], [-140.0, 0.0, 0.0], [0.0, -120.0, 0.0]]
    )
    projections = np.stack(
        [intrinsic @ np.c_[np.eye(3), translation] for translation in translations]
    )
    calibration = {
        "cameras": [
            {
                "name": name,
                "K": intrinsic.tolist(),
                "R": np.eye(3).tolist(),
                "t": translation.tolist(),
                "dist_coeffs": [0.0, 0.0, 0.0, 0.0, 0.0],
            }
            for name, translation in zip(camera_names, translations)
        ]
    }
    calibration_path = data_root / "calibration.yaml"
    calibration_path.write_text(
        yaml.safe_dump(calibration, sort_keys=False), encoding="utf-8"
    )

    frames = np.arange(frame_count, dtype=np.float64)
    base_offsets = np.asarray([-75.0, 0.0, 75.0])
    trajectories = np.empty((frame_count, 3, 5, 3), dtype=np.float64)
    keypoint_offsets = np.asarray(
        [
            [0.0, 0.0, 25.0],
            [0.0, 5.0, 50.0],
            [-12.0, 8.0, 0.0],
            [12.0, 8.0, 0.0],
            [0.0, -18.0, 0.0],
        ]
    )
    for animal in range(3):
        center = np.stack(
            [
                base_offsets[animal] + 12.0 * np.sin(frames * 0.13 + animal),
                -20.0 + animal * 20.0 + 9.0 * np.cos(frames * 0.09 + animal * 0.7),
                np.full(frame_count, 800.0),
            ],
            axis=1,
        )
        trajectories[:, animal] = center[:, None] + keypoint_offsets[None]

    identity_order_by_instance = np.asarray(
        [[0, 1, 2], [2, 0, 1], [1, 2, 0]], dtype=np.int64
    )
    rng = np.random.default_rng(20260717)
    brightness = rng.integers(10, 85, size=frame_count)
    colors = [(40, 40, 245), (40, 220, 40), (235, 80, 40)]
    video_paths = []
    for camera_index, camera_name in enumerate(camera_names):
        pixels_by_identity = project(trajectories, projections[camera_index])
        points = np.empty((frame_count, 3, 5, 3), dtype=np.float32)
        order = identity_order_by_instance[camera_index]
        points[..., 2] = 0.99
        points[..., :2] = pixels_by_identity[:, order].astype(np.float32)
        pose_dir = output_root / "stages" / "pose2d" / camera_name
        pose_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            pose_dir / "dlc_video_poses.npz",
            keypoints=points,
            keypoint_names=np.asarray(keypoint_names),
        )

        video_path = data_root / f"{camera_name}.avi"
        writer = cv2.VideoWriter(
            str(video_path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (width, height)
        )
        if not writer.isOpened():
            raise RuntimeError(f"Cannot create synthetic video: {video_path}")
        for frame_index in range(frame_count):
            image = np.full(
                (height, width, 3), int(brightness[frame_index]), dtype=np.uint8
            )
            for identity in range(3):
                for keypoint in range(5):
                    location = tuple(
                        np.rint(pixels_by_identity[frame_index, identity, keypoint]).astype(int)
                    )
                    cv2.circle(image, location, 5 if keypoint == 0 else 3, colors[identity], -1)
            cv2.putText(
                image, f"{camera_name} frame={frame_index}", (8, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1,
            )
            writer.write(image)
        writer.release()
        capture = cv2.VideoCapture(str(video_path))
        decoded_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        decoded_fps = float(capture.get(cv2.CAP_PROP_FPS))
        ok, decoded = capture.read()
        capture.release()
        if not ok or decoded is None or decoded_frames != frame_count or abs(decoded_fps - fps) > 0.01:
            raise RuntimeError(f"Synthetic video validation failed: {video_path}")
        video_paths.append(video_path)

    identity_csv = data_root / "provided_identity.csv"
    with identity_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(range(3))
        writer.writerows([animal_ids] * frame_count)

    config = {
        "schema_version": 1,
        "project": {
            "name": "synthetic_custom_3cam_3animal_5kp",
            "output_dir": str(output_root),
            "cache_dir": str(cache_root),
            "resume": True,
        },
        "pipeline": {
            "stages": [
                "preflight", "sync_check", "reconstruction", "quality_report",
                "social_features", "behavior_l1", "behavior_l2_init",
                "behavior_l2_aca", "behavior_map",
            ]
        },
        "dataset": {
            "fps": fps,
            "fps_tolerance": 0.01,
            "require_equal_resolution": True,
            "frame_start": 0,
            "frame_stop": frame_count,
            "animal_count": 3,
            "animal_ids": animal_ids,
            "output_stem": "synthetic-3x3x5",
            "sync_diagnostics": {
                "reference_camera": camera_names[0],
                "sample_frame_count": frame_count,
                "max_lag_frames": 5,
                "downscale_width": 160,
                "smoothing_window": 3,
                "minimum_peak_correlation": 0.5,
                "minimum_peak_margin": 0.0,
                "mismatch_tolerance_frames": 0,
                "fail_on_confident_mismatch": True,
            },
            "cameras": [
                {
                    "name": name,
                    "video": str(video),
                    "calibration_index": index,
                    "sync_offset_frames": 0,
                }
                for index, (name, video) in enumerate(zip(camera_names, video_paths))
            ],
        },
        "calibration": {
            "format": "opencv_yaml",
            "path": str(calibration_path),
            "length_unit": "synthetic_mm",
            "use_distortion": False,
            "reprojection_warning_px": 1.0,
        },
        "pose": {
            "keypoints": keypoint_names,
            "skeleton": skeleton,
            "score_threshold": 0.5,
        },
        "arena": {
            "size_mm": [400.0, 300.0, 200.0],
            "ground_axis": "z",
            "ground_keypoints": ["paw_left", "paw_right", "tail_base"],
            "rois": [],
        },
        "models": {
            "segmentation": {
                "backend": "vistr", "checkpoint": str(args.segmentation_checkpoint)
            },
            "pose": {
                "backend": "deeplabcut_tensorflow",
                "checkpoint_prefix": str(args.pose_checkpoint_prefix),
            },
            "identity": {
                "backend": "efficientnet_b4", "checkpoint": str(args.identity_checkpoint)
            },
        },
        "identity": {
            "source": "provided_csv",
            "corrected_csv": str(identity_csv),
            "csv_track_order": [0, 1, 2],
        },
        "inference": {
            "device": "cuda:0",
            "cross_view_matching_mode": "auto",
            "cross_view_matching_max_exhaustive_candidates": 4096,
            "cross_view_matching_beam_width": 16,
            "cross_view_matching_min_cameras_before_prune": 3,
            "cross_view_matching_allow_unsafe_exhaustive": False,
            "triangulation_mode": "robust_subset",
            "triangulation_min_views": 2,
            "robust_reprojection_threshold_px": 2.0,
            "max_mean_reprojection_px": 1.0,
        },
        "quality": {
            "fail_on_threshold": True,
            "max_nan_fraction": 0.0,
            "max_mean_reprojection_px": 1.0,
            "max_p95_reprojection_px": 1.0,
            "max_frame_mean_reprojection_px": 1.0,
            "max_camera_p95_reprojection_px": 1.0,
            "maximum_identity_switch_frames": 0,
            "maximum_point_jump": 10.0,
            "maximum_bone_length": 100.0,
            "top_k_reprojection_frames": 2,
        },
        "behavior": {
            "enabled": True,
            "social_features": {
                "center_keypoint": "center",
                "scale_keypoint": "upper",
                "target_length": 25.0,
                "speed_smoothing_span": 7,
                "selected_coordinates": {
                    name: ["x", "y", "z"] for name in keypoint_names
                },
            },
            "l1": {
                "neighbors": 5,
                "umap_min_dist": 0.2,
                "cluster_count": 4,
                "kmeans_repetitions": 5,
                "maximum_segment_length": 4,
                "batch_length": frame_count,
                "random_seed": 20260717,
            },
            "l2": {
                "cluster_count": 3,
                "minimum_length": 2,
                "maximum_length": 5,
                "kernel_sigma": 10.0,
                "kmeans_repetitions": 5,
                "maximum_iterations": 10,
                "random_seed": 20260717,
            },
            "map": {
                "random_seed": 20260717,
                "frame_neighbors": 5,
                "module_neighbors": 5,
                "umap_min_dist": 0.1,
                "dtak_sigma": 1.0,
                "density_precision": 0.05,
                "density_sigma": 2.0,
                "parameter_scope": "synthetic configurable-dimension regression only",
            },
        },
    }
    config_path = root / "synthetic_custom.yaml"
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    ground_truth_path = data_root / "ground_truth_3d.npz"
    np.savez_compressed(
        ground_truth_path,
        identity_coords3d=trajectories,
        keypoint_names=np.asarray(keypoint_names),
        animal_ids=np.asarray(animal_ids),
        projections=projections,
        identity_order_by_instance=identity_order_by_instance,
    )
    summary = {
        "success": True,
        "config": str(config_path),
        "root": str(root),
        "frame_count": frame_count,
        "camera_count": 3,
        "animal_count": 3,
        "keypoint_count": 5,
        "fps": fps,
        "video_paths": [str(path) for path in video_paths],
        "calibration": str(calibration_path),
        "ground_truth": str(ground_truth_path),
    }
    summary_path = root / "fixture_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
