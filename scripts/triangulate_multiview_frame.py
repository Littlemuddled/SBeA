#!/usr/bin/env python3
"""Match two instances across four cameras and triangulate a real 3D frame."""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.io import loadmat, savemat


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pose-root", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--video-pattern", required=True, help="Python format string containing {camera}")
    parser.add_argument("--official-id3d", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--score-threshold", type=float, default=0.5)
    parser.add_argument(
        "--camera-matrix-order",
        default="3,0,1,2",
        help="Projection-matrix indices for video cameras 0..3; MATLAB stores secondary1..3,primary",
    )
    return parser.parse_args()


def load_poses(root: Path) -> tuple[np.ndarray, np.ndarray, list[str]]:
    points = np.zeros((4, 2, 16, 2), dtype=float)
    scores = np.zeros((4, 2, 16), dtype=float)
    names = []
    for camera in range(4):
        for instance in range(2):
            path = root / f"camera-{camera}" / f"dlc_frame0_instance{instance}.json"
            payload = json.loads(path.read_text(encoding="utf-8"))
            if not names:
                names = [item["name"] for item in payload["keypoints"]]
            points[camera, instance] = [[item["x"], item["y"]] for item in payload["keypoints"]]
            scores[camera, instance] = [item["score"] for item in payload["keypoints"]]
    return points, scores, names


def triangulate(observations: np.ndarray, projection: np.ndarray) -> np.ndarray:
    rows = []
    for (x, y), matrix in zip(observations, projection):
        rows.extend([x * matrix[2] - matrix[0], y * matrix[2] - matrix[1]])
    _, _, vh = np.linalg.svd(np.asarray(rows))
    homogeneous = vh[-1]
    return homogeneous[:3] / homogeneous[3]


def project(point: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    value = matrix @ np.r_[point, 1.0]
    return value[:2] / value[2]


def reconstruct_assignment(
    points: np.ndarray,
    scores: np.ndarray,
    projection: np.ndarray,
    mapping: np.ndarray,
    threshold: float,
) -> tuple[np.ndarray, np.ndarray]:
    coords = np.full((2, 16, 3), np.nan)
    errors = np.full((2, 16, 4), np.nan)
    for animal in range(2):
        for keypoint in range(16):
            instance_indices = mapping[:, animal]
            confidence = scores[np.arange(4), instance_indices, keypoint]
            valid = confidence >= threshold
            if valid.sum() < 2:
                valid = np.argsort(confidence)[-2:]
                valid_mask = np.zeros(4, dtype=bool)
                valid_mask[valid] = True
                valid = valid_mask
            observations = points[np.arange(4), instance_indices, keypoint]
            point3d = triangulate(observations[valid], projection[:, :, valid].transpose(2, 0, 1))
            coords[animal, keypoint] = point3d
            for camera in np.flatnonzero(valid):
                errors[animal, keypoint, camera] = np.linalg.norm(
                    observations[camera] - project(point3d, projection[:, :, camera])
                )
    return coords, errors


def official_ground_points(path: Path) -> np.ndarray:
    values = loadmat(path, squeeze_me=True)["coords3d"][0]
    return values.reshape(2, 16, 3)


def compare_official(
    reconstructed: np.ndarray,
    ground: np.ndarray,
    rotation: np.ndarray,
    translation: np.ndarray,
) -> dict:
    candidates = {
        "ground_R_plus_t": ground @ rotation + translation,
        "ground_RT_plus_t": ground @ rotation.T + translation,
        "ground_minus_t_R": (ground - translation) @ rotation,
        "ground_minus_t_RT": (ground - translation) @ rotation.T,
    }
    results = []
    for name, candidate in candidates.items():
        for permutation in ([0, 1], [1, 0]):
            delta = reconstructed - candidate[permutation]
            distances = np.linalg.norm(delta, axis=2)
            results.append(
                {
                    "transform": name,
                    "animal_permutation": permutation,
                    "rmse": float(np.sqrt(np.nanmean(delta**2))),
                    "median_point_distance": float(np.nanmedian(distances)),
                    "mean_point_distance": float(np.nanmean(distances)),
                }
            )
    return min(results, key=lambda item: item["rmse"]), results


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    points, scores, keypoint_names = load_poses(args.pose_root)
    calibration = loadmat(args.calibration, squeeze_me=True, struct_as_record=False)["caliParams"]
    projection = np.asarray(calibration.cam_mat_all, dtype=float)
    if projection.shape != (3, 4, 4):
        raise RuntimeError(f"Unexpected camera matrix shape: {projection.shape}")
    matrix_order = [int(value) for value in args.camera_matrix_order.split(",")]
    if sorted(matrix_order) != [0, 1, 2, 3]:
        raise RuntimeError(f"Invalid camera matrix order: {matrix_order}")
    projection = projection[:, :, matrix_order]

    candidates = []
    for bits in itertools.product((0, 1), repeat=3):
        first = np.asarray((0,) + bits)
        mapping = np.stack([first, 1 - first], axis=1)
        coords, errors = reconstruct_assignment(
            points, scores, projection, mapping, args.score_threshold
        )
        candidates.append(
            {
                "mapping": mapping,
                "coords": coords,
                "errors": errors,
                "mean_reprojection_error": float(np.nanmean(errors)),
                "median_reprojection_error": float(np.nanmedian(errors)),
            }
        )
    selected = min(candidates, key=lambda item: item["mean_reprojection_error"])
    coords = selected["coords"]
    errors = selected["errors"]
    if not np.isfinite(coords).all():
        raise RuntimeError("Triangulation produced non-finite coordinates")

    comparison = None
    all_comparisons = None
    if args.official_id3d is not None:
        comparison, all_comparisons = compare_official(
            coords,
            official_ground_points(args.official_id3d),
            np.asarray(calibration.rotation, dtype=float),
            np.asarray(calibration.translation, dtype=float),
        )
    summary = {
        "pose_root": str(args.pose_root),
        "calibration": str(args.calibration),
        "score_threshold": args.score_threshold,
        "video_camera_to_projection_matrix_order": matrix_order,
        "selected_camera_instance_mapping": selected["mapping"].tolist(),
        "mean_reprojection_error_pixels": selected["mean_reprojection_error"],
        "median_reprojection_error_pixels": selected["median_reprojection_error"],
        "per_keypoint_mean_reprojection_error_pixels": np.nanmean(errors, axis=2).tolist(),
        "candidate_assignments": [
            {
                "mapping": item["mapping"].tolist(),
                "mean_reprojection_error_pixels": item["mean_reprojection_error"],
                "median_reprojection_error_pixels": item["median_reprojection_error"],
            }
            for item in candidates
        ],
        "coords3d_shape": list(coords.shape),
        "coords3d_min": float(coords.min()),
        "coords3d_max": float(coords.max()),
        "official_comparison_best": comparison,
        "official_comparison_all": all_comparisons,
        "keypoint_names": keypoint_names,
    }
    (args.output_dir / "frame0_triangulation_metrics.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    np.savez_compressed(
        args.output_dir / "frame0_raw3d.npz",
        coords3d=coords,
        reprojection_errors=errors,
        mapping=selected["mapping"],
        points2d=points,
        scores2d=scores,
    )
    savemat(
        args.output_dir / "rec11-A1A2-20220803-frame0-raw3d.mat",
        {"coords3d": coords.reshape(1, -1), "name3d": np.asarray(["track0", "track1"], dtype=object)},
        do_compression=True,
    )

    panels = []
    colors = [(40, 60, 255), (255, 160, 30)]
    for camera in range(4):
        capture = cv2.VideoCapture(args.video_pattern.format(camera=camera))
        ok, frame = capture.read()
        capture.release()
        if not ok:
            raise RuntimeError(f"Cannot read camera {camera} frame 0")
        for animal in range(2):
            instance = int(selected["mapping"][camera, animal])
            for keypoint in range(16):
                measured = tuple(np.rint(points[camera, instance, keypoint]).astype(int))
                reproj = tuple(np.rint(project(coords[animal, keypoint], projection[:, :, camera])).astype(int))
                cv2.circle(frame, measured, 3, colors[animal], -1)
                cv2.drawMarker(frame, reproj, colors[animal], cv2.MARKER_CROSS, 8, 1)
        cv2.putText(frame, f"camera {camera}: dot=2D, cross=reprojection", (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        panels.append(cv2.resize(frame, (644, 482), interpolation=cv2.INTER_AREA))
    montage = np.concatenate([np.concatenate(panels[:2], axis=1), np.concatenate(panels[2:], axis=1)], axis=0)
    if not cv2.imwrite(str(args.output_dir / "frame0_reprojection.png"), montage):
        raise RuntimeError("Cannot write reprojection montage")
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
