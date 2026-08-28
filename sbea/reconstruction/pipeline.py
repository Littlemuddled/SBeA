#!/usr/bin/env python3
"""把多视角二维姿态重建为 Python 原生 NPZ 三维轨迹。"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
from pathlib import Path

import numpy as np


from sbea.calibration import MultiCameraCalibration, load_calibration


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pose-root", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument(
        "--calibration-format", choices=("npz", "opencv_yaml"), default="npz"
    )
    parser.add_argument("--use-distortion", action="store_true")
    parser.add_argument("--corrected-identity-csv", type=Path, required=True)
    parser.add_argument("--reference-id3d", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--score-threshold", type=float, default=0.5)
    parser.add_argument("--max-mean-reprojection", type=float, default=100.0)
    parser.add_argument(
        "--diagnostic-output-on-quality-failure",
        action="store_true",
        help=(
            "超出重投影门限时仍写带quality_passed=false的诊断NPZ/JSON，"
            "写完后保持非零退出；不得作为验收成功产物"
        ),
    )
    parser.add_argument(
        "--triangulation-mode",
        choices=("linear", "robust_subset"),
        default="linear",
        help="使用全部有效视角线性三角化，或通过视角子集稳健优化",
    )
    parser.add_argument("--robust-reprojection-threshold-px", type=float, default=45.0)
    parser.add_argument("--robust-min-views", type=int, default=2)
    parser.add_argument(
        "--cross-view-matching-mode",
        choices=("auto", "exhaustive", "beam"),
        default="auto",
    )
    parser.add_argument("--cross-view-matching-max-exhaustive-candidates", type=int, default=4096)
    parser.add_argument("--cross-view-matching-beam-width", type=int, default=128)
    parser.add_argument("--cross-view-matching-min-cameras-before-prune", type=int, default=3)
    parser.add_argument("--cross-view-matching-allow-unsafe-exhaustive", action="store_true")
    parser.add_argument("--camera-names", default="camera-0,camera-1,camera-2,camera-3")
    parser.add_argument("--ground-keypoint-indices", default="8,9,10,11")
    parser.add_argument("--output-stem", default="rec11-A1A2-20220803")
    parser.add_argument(
        "--identity-source-note",
        default="Reference corrected identity baseline",
    )
    parser.add_argument(
        "--identity-csv-track-order",
        default="1,0",
        help="Corrected-identity CSV columns corresponding to camera-0-anchored tracks 0 and 1",
    )
    parser.add_argument(
        "--camera-matrix-order",
        default="3,0,1,2",
        help="Projection-matrix indices for video cameras 0..3",
    )
    return parser.parse_args()


def load_camera_poses(root: Path, camera_names: list[str]) -> tuple[np.ndarray, list[str]]:
    camera_points = []
    names: list[str] = []
    for camera_name in camera_names:
        path = root / camera_name / "dlc_video_poses.npz"
        with np.load(path) as payload:
            points = np.asarray(payload["keypoints"], dtype=float)
            file_names = [str(value) for value in payload["keypoint_names"]]
        if points.ndim != 4 or points.shape[-1] != 3:
            raise RuntimeError(f"Unexpected pose shape in {path}: {points.shape}")
        if np.isinf(points).any():
            raise RuntimeError(f"Infinite 2D pose values in {path}")
        if not names:
            names = file_names
        elif file_names != names:
            raise RuntimeError(f"Keypoint names differ in {path}")
        camera_points.append(points)
    frame_counts = {item.shape[0] for item in camera_points}
    if len(frame_counts) != 1:
        raise RuntimeError(f"Camera frame counts differ: {sorted(frame_counts)}")
    nonframe_shapes = {item.shape[1:] for item in camera_points}
    if len(nonframe_shapes) != 1:
        raise RuntimeError(f"Camera pose shapes differ: {sorted(nonframe_shapes)}")
    if len(names) != camera_points[0].shape[2]:
        raise RuntimeError("Keypoint name count does not match pose tensor")
    return np.stack(camera_points, axis=0), names


def triangulate(observations: np.ndarray, matrices: np.ndarray) -> np.ndarray:
    rows = []
    for (x, y), matrix in zip(observations, matrices):
        rows.extend((x * matrix[2] - matrix[0], y * matrix[2] - matrix[1]))
    _, _, vh = np.linalg.svd(np.asarray(rows))
    homogeneous = vh[-1]
    if abs(homogeneous[3]) < 1e-12:
        raise RuntimeError("Degenerate homogeneous coordinate during triangulation")
    return homogeneous[:3] / homogeneous[3]


def reconstruct_mapping(
    frame_points: np.ndarray,
    raw_frame_points: np.ndarray,
    calibration: MultiCameraCalibration,
    mapping: np.ndarray,
    score_threshold: float,
) -> tuple[np.ndarray, np.ndarray]:
    camera_count, animal_count, keypoint_count = frame_points.shape[:3]
    coords = np.full((animal_count, keypoint_count, 3), np.nan)
    errors = np.full((animal_count, keypoint_count, camera_count), np.nan)
    for animal in range(animal_count):
        instance_indices = mapping[:, animal]
        for keypoint in range(keypoint_count):
            observations = frame_points[np.arange(camera_count), instance_indices, keypoint, :2]
            confidence = frame_points[np.arange(camera_count), instance_indices, keypoint, 2]
            valid = (
                (confidence >= score_threshold)
                & np.isfinite(confidence)
                & np.isfinite(observations).all(axis=1)
            )
            if valid.sum() < 2:
                candidates = np.flatnonzero(
                    np.isfinite(confidence) & np.isfinite(observations).all(axis=1)
                )
                if candidates.size >= 2:
                    selected_views = candidates[np.argsort(confidence[candidates])[-2:]]
                    valid = np.zeros(camera_count, dtype=bool)
                    valid[selected_views] = True
                else:
                    continue
            point = triangulate(observations[valid], calibration.projection[valid])
            coords[animal, keypoint] = point
            for camera in np.flatnonzero(valid):
                raw_observation = raw_frame_points[camera, instance_indices[camera], keypoint, :2]
                errors[animal, keypoint, camera] = np.linalg.norm(
                    raw_observation - calibration.project_point(point, camera)
                )
    return coords, errors


def calibration_prefix(
    calibration: MultiCameraCalibration, camera_count: int
) -> MultiCameraCalibration:
    """Return the leading cameras without changing their calibration semantics."""
    return MultiCameraCalibration(
        projection=calibration.projection[:camera_count],
        source_format=calibration.source_format,
        use_distortion=calibration.use_distortion,
        intrinsics=(
            None if calibration.intrinsics is None
            else calibration.intrinsics[:camera_count]
        ),
        rotations=(
            None if calibration.rotations is None
            else calibration.rotations[:camera_count]
        ),
        translations=(
            None if calibration.translations is None
            else calibration.translations[:camera_count]
        ),
        distortion=(
            None if calibration.distortion is None
            else calibration.distortion[:camera_count]
        ),
    )


def resolve_cross_view_matching_mode(
    requested_mode: str,
    exhaustive_candidate_count: int,
    maximum_exhaustive_candidates: int,
    allow_unsafe_exhaustive: bool,
) -> str:
    if requested_mode == "auto":
        return (
            "exhaustive"
            if exhaustive_candidate_count <= maximum_exhaustive_candidates
            else "beam"
        )
    if (
        requested_mode == "exhaustive"
        and exhaustive_candidate_count > maximum_exhaustive_candidates
        and not allow_unsafe_exhaustive
    ):
        raise RuntimeError(
            f"Exhaustive cross-view matching needs {exhaustive_candidate_count} candidates "
            f"per frame, above limit {maximum_exhaustive_candidates}; "
            "use auto/beam or explicitly allow unsafe exhaustive matching"
        )
    return requested_mode


def score_mappings(
    frame_points: np.ndarray,
    raw_frame_points: np.ndarray,
    calibration: MultiCameraCalibration,
    mappings: np.ndarray,
    score_threshold: float,
) -> np.ndarray:
    scores = np.empty(len(mappings), dtype=np.float64)
    for index, mapping in enumerate(mappings):
        _, residuals = reconstruct_mapping(
            frame_points, raw_frame_points, calibration, mapping, score_threshold
        )
        finite = residuals[np.isfinite(residuals)]
        scores[index] = float(np.mean(finite)) if finite.size else 1e12
    return scores


def select_cross_view_mapping(
    frame_points: np.ndarray,
    raw_frame_points: np.ndarray,
    calibration: MultiCameraCalibration,
    permutations: list[tuple[int, ...]],
    score_threshold: float,
    mode: str,
    exhaustive_mappings: np.ndarray | None,
    beam_width: int,
    minimum_cameras_before_prune: int,
) -> tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """使用穷举或有界束搜索选择跨视角实例映射。"""
    camera_count, animal_count = frame_points.shape[:2]
    if mode == "exhaustive":
        if exhaustive_mappings is None:
            raise RuntimeError("Exhaustive mapping table was not initialized")
        scores = score_mappings(
            frame_points, raw_frame_points, calibration,
            exhaustive_mappings, score_threshold,
        )
        best = int(np.argmin(scores))
        coordinates, errors = reconstruct_mapping(
            frame_points, raw_frame_points, calibration,
            exhaustive_mappings[best], score_threshold,
        )
        return (
            best, coordinates, errors, exhaustive_mappings[best],
            scores, len(exhaustive_mappings),
        )

    partials = np.arange(animal_count, dtype=np.int16)[None, None, :]
    evaluated_count = 0
    final_scores = None
    for camera_index in range(1, camera_count):
        expansions = np.asarray(
            [
                np.concatenate([partial, np.asarray(permutation, dtype=np.int16)[None]], axis=0)
                for partial in partials
                for permutation in permutations
            ],
            dtype=np.int16,
        )
        current_camera_count = camera_index + 1
        at_final_camera = current_camera_count == camera_count
        if (
            not at_final_camera
            and current_camera_count < minimum_cameras_before_prune
        ):
            partials = expansions
            continue
        prefix = calibration_prefix(calibration, current_camera_count)
        scores = score_mappings(
            frame_points[:current_camera_count],
            raw_frame_points[:current_camera_count],
            prefix,
            expansions,
            score_threshold,
        )
        evaluated_count += len(expansions)
        if at_final_camera:
            partials = expansions
            final_scores = scores
        elif current_camera_count >= minimum_cameras_before_prune:
            keep = np.argsort(scores, kind="stable")[:beam_width]
            partials = expansions[keep]
        else:
            partials = expansions
    if final_scores is None:
        raise RuntimeError("Beam matching did not evaluate a complete camera mapping")
    best = int(np.argmin(final_scores))
    coordinates, errors = reconstruct_mapping(
        frame_points, raw_frame_points, calibration, partials[best], score_threshold
    )
    return (
        best, coordinates, errors, partials[best],
        final_scores, evaluated_count,
    )


def reconstruct_mapping_robust(
    frame_points: np.ndarray,
    raw_frame_points: np.ndarray,
    calibration: MultiCameraCalibration,
    mapping: np.ndarray,
    score_threshold: float,
    reprojection_threshold: float,
    minimum_views: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Refine a fixed cross-view mapping with exact subset hypotheses per keypoint."""
    camera_count, animal_count, keypoint_count = frame_points.shape[:3]
    coords = np.full((animal_count, keypoint_count, 3), np.nan)
    errors = np.full((animal_count, keypoint_count, camera_count), np.nan)
    valid_mask = np.zeros((animal_count, keypoint_count, camera_count), dtype=bool)
    inlier_mask = np.zeros_like(valid_mask)
    changed_points = 0
    for animal in range(animal_count):
        instance_indices = mapping[:, animal]
        for keypoint in range(keypoint_count):
            confidence = frame_points[np.arange(camera_count), instance_indices, keypoint, 2]
            valid_views = np.flatnonzero(confidence >= score_threshold)
            if valid_views.size < minimum_views:
                valid_views = np.argsort(confidence)[-minimum_views:]
            valid_mask[animal, keypoint, valid_views] = True
            observations = frame_points[
                np.arange(camera_count), instance_indices, keypoint, :2
            ]
            raw_observations = raw_frame_points[
                np.arange(camera_count), instance_indices, keypoint, :2
            ]
            hypotheses = [
                triangulate(observations[valid_views], calibration.projection[valid_views])
            ]
            for subset in itertools.combinations(valid_views.tolist(), minimum_views):
                subset = np.asarray(subset, dtype=int)
                hypotheses.append(
                    triangulate(observations[subset], calibration.projection[subset])
                )
            residuals = np.asarray(
                [
                    [
                        np.linalg.norm(
                            raw_observations[camera]
                            - calibration.project_point(point, camera)
                        )
                        for camera in valid_views
                    ]
                    for point in hypotheses
                ]
            )
            candidate_inliers = residuals <= reprojection_threshold
            counts = candidate_inliers.sum(axis=1)
            medians = np.asarray(
                [
                    np.median(row[mask]) if mask.any() else np.inf
                    for row, mask in zip(residuals, candidate_inliers)
                ]
            )
            means = np.asarray(
                [
                    np.mean(row[mask]) if mask.any() else np.inf
                    for row, mask in zip(residuals, candidate_inliers)
                ]
            )
            best = int(np.lexsort((means, medians, -counts))[0])
            if counts[best] >= minimum_views:
                selected_views = valid_views[candidate_inliers[best]]
            else:
                selected_views = valid_views
            point = triangulate(
                observations[selected_views], calibration.projection[selected_views]
            )
            coords[animal, keypoint] = point
            inlier_mask[animal, keypoint, selected_views] = True
            changed_points += int(selected_views.size < valid_views.size)
            for camera in valid_views:
                errors[animal, keypoint, camera] = np.linalg.norm(
                    raw_observations[camera] - calibration.project_point(point, camera)
                )
    return coords, errors, valid_mask, inlier_mask, changed_points


def rodrigues(vector: np.ndarray) -> np.ndarray:
    angle = float(np.linalg.norm(vector))
    if angle < 1e-12:
        return np.eye(3)
    axis = vector / angle
    x, y, z = axis
    skew = np.asarray([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    return np.eye(3) + np.sin(angle) * skew + (1.0 - np.cos(angle)) * (skew @ skew)


def rotate_ground_sequence(
    coords: np.ndarray, ground_keypoints: list[int]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    # 使用全部地面关键点拟合一个全片段固定变换，避免逐帧坐标系抖动。
    plane_data = coords[:, :, ground_keypoints, :].reshape(-1, 3)
    centered = plane_data - plane_data.mean(axis=0)
    _, _, vh = np.linalg.svd(centered, full_matrices=False)
    normal = vh[-1]
    # SVD 符号本身不唯一，固定法向方向后再旋转到 +Z。
    if normal[2] > 0:
        normal = -normal
    target = np.asarray([0.0, 0.0, 1.0])
    cosine = float(np.clip(target @ normal / np.linalg.norm(normal), -1.0, 1.0))
    cross = np.cross(normal, target)
    cross_norm = float(np.linalg.norm(cross))
    if cross_norm < 1e-12:
        rotation = np.eye(3)
    else:
        rotation_vector = cross / cross_norm * np.arccos(cosine)
        rotation = rodrigues(rotation_vector)
    # MATLAB uses rot_mat * column vectors. Set the fitted floor mean to Z=0.
    rotated = coords @ rotation.T
    floor_mean_z = float(rotated[:, :, ground_keypoints, 2].mean())
    translation = np.asarray([0.0, 0.0, -floor_mean_z])
    rotated += translation
    return rotated, rotation, translation, normal


def read_identity(
    path: Path, frame_count: int, animal_count: int
) -> tuple[list[str], np.ndarray]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.reader(handle))
    if len(rows) < frame_count + 1 or len(rows[0]) != animal_count:
        raise RuntimeError(f"Identity CSV has insufficient data: {path}")
    values = np.asarray(rows[1 : frame_count + 1], dtype=object)
    names = sorted(set(values.reshape(-1).tolist()))
    if len(names) != animal_count:
        raise RuntimeError(f"Expected {animal_count} identities, got {names}")
    for frame_index, row in enumerate(values):
        if sorted(row.tolist()) != names:
            raise RuntimeError(f"Invalid corrected identity row {frame_index}: {row.tolist()}")
    return names, values


def main() -> int:
    args = parse_args()
    if args.robust_min_views < 2:
        raise ValueError("robust-min-views must be at least two")
    if args.robust_reprojection_threshold_px <= 0:
        raise ValueError("robust-reprojection-threshold-px must be positive")
    if args.cross_view_matching_max_exhaustive_candidates < 1:
        raise ValueError("cross-view matching exhaustive candidate limit must be positive")
    if args.cross_view_matching_beam_width < 1:
        raise ValueError("cross-view matching beam width must be positive")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    camera_names = [value.strip() for value in args.camera_names.split(",") if value.strip()]
    if len(camera_names) < 2 or len(set(camera_names)) != len(camera_names):
        raise RuntimeError(f"Invalid camera names: {camera_names}")
    camera_points, keypoint_names = load_camera_poses(args.pose_root, camera_names)
    camera_count, frame_count, animal_count, keypoint_count = camera_points.shape[:4]
    if not 2 <= args.cross_view_matching_min_cameras_before_prune <= camera_count:
        raise ValueError(
            "cross-view matching min cameras before prune must be between two and camera count"
        )
    matrix_order = [int(value) for value in args.camera_matrix_order.split(",")]
    if len(matrix_order) != camera_count or len(set(matrix_order)) != camera_count:
        raise RuntimeError(f"Invalid camera matrix order: {matrix_order}")
    calibration = load_calibration(
        args.calibration,
        source_format=args.calibration_format,
        camera_order=matrix_order,
        use_distortion=args.use_distortion,
    )
    triangulation_points = camera_points.copy()
    triangulation_points[..., :2] = calibration.undistort_observations(camera_points[..., :2])
    identity_names, frame_identity = read_identity(
        args.corrected_identity_csv, frame_count, animal_count
    )
    identity_track_order = [int(value) for value in args.identity_csv_track_order.split(",")]
    if sorted(identity_track_order) != list(range(animal_count)):
        raise RuntimeError(f"Invalid identity CSV track order: {identity_track_order}")
    identity_for_track = frame_identity[:, identity_track_order]

    permutations = list(itertools.permutations(range(animal_count)))
    exhaustive_candidate_count = len(permutations) ** (camera_count - 1)
    requested_matching_mode = args.cross_view_matching_mode
    resolved_matching_mode = resolve_cross_view_matching_mode(
        requested_matching_mode,
        exhaustive_candidate_count,
        args.cross_view_matching_max_exhaustive_candidates,
        args.cross_view_matching_allow_unsafe_exhaustive,
    )
    if (
        resolved_matching_mode == "beam"
        and exhaustive_candidate_count
        > args.cross_view_matching_max_exhaustive_candidates
        and camera_count <= args.cross_view_matching_min_cameras_before_prune
    ):
        raise RuntimeError(
            "Configured beam search cannot prune before the final camera and would not "
            "bound matching work; lower cross-view matching min cameras before prune, "
            "raise the exhaustive limit, or add another calibrated view"
        )
    exhaustive_mappings = None
    if resolved_matching_mode == "exhaustive":
        exhaustive_mappings = np.stack(
            [
                np.asarray(
                    (tuple(range(animal_count)),) + view_permutations,
                    dtype=np.int16,
                )
                for view_permutations in itertools.product(
                    permutations, repeat=camera_count - 1
                )
            ]
        )

    raw_coords = np.empty((frame_count, animal_count, keypoint_count, 3), dtype=float)
    linear_raw_coords = np.empty_like(raw_coords)
    reprojection_errors = np.empty(
        (frame_count, animal_count, keypoint_count, camera_count), dtype=float
    )
    linear_reprojection_errors = np.empty_like(reprojection_errors)
    triangulation_valid_mask = np.zeros_like(reprojection_errors, dtype=bool)
    triangulation_inlier_mask = np.zeros_like(reprojection_errors, dtype=bool)
    robust_changed_points = 0
    selected_mapping = np.empty((frame_count, camera_count, animal_count), dtype=np.int16)
    selected_candidate = np.empty(frame_count, dtype=np.int32)
    candidate_mean_error_rows: list[np.ndarray] = []
    evaluated_candidate_counts = np.empty(frame_count, dtype=np.int64)

    for frame_index in range(frame_count):
        (
            best_index, linear_coords, linear_errors, mapping,
            frame_candidate_errors, evaluated_count,
        ) = select_cross_view_mapping(
            triangulation_points[:, frame_index],
            camera_points[:, frame_index],
            calibration,
            permutations,
            args.score_threshold,
            resolved_matching_mode,
            exhaustive_mappings,
            args.cross_view_matching_beam_width,
            args.cross_view_matching_min_cameras_before_prune,
        )
        candidate_mean_error_rows.append(frame_candidate_errors)
        evaluated_candidate_counts[frame_index] = evaluated_count
        linear_raw_coords[frame_index] = linear_coords
        linear_reprojection_errors[frame_index] = linear_errors
        if args.triangulation_mode == "robust_subset":
            coords, errors, valid_mask, inlier_mask, changed = reconstruct_mapping_robust(
                triangulation_points[:, frame_index],
                camera_points[:, frame_index],
                calibration,
                mapping,
                args.score_threshold,
                args.robust_reprojection_threshold_px,
                args.robust_min_views,
            )
            robust_changed_points += changed
        else:
            coords, errors = linear_coords, linear_errors
            valid_mask = np.isfinite(linear_errors)
            inlier_mask = valid_mask.copy()
        raw_coords[frame_index] = coords
        reprojection_errors[frame_index] = errors
        triangulation_valid_mask[frame_index] = valid_mask
        triangulation_inlier_mask[frame_index] = inlier_mask
        selected_mapping[frame_index] = mapping
        selected_candidate[frame_index] = best_index
        if (frame_index + 1) % 100 == 0:
            print(f"triangulated_frames={frame_index + 1}/{frame_count}", flush=True)

    candidate_widths = {len(row) for row in candidate_mean_error_rows}
    if len(candidate_widths) != 1:
        raise RuntimeError(f"Cross-view candidate widths changed by frame: {candidate_widths}")
    candidate_mean_errors = np.stack(candidate_mean_error_rows)

    ground_keypoints = [int(value) for value in args.ground_keypoint_indices.split(",")]
    if not ground_keypoints or min(ground_keypoints) < 0 or max(ground_keypoints) >= keypoint_count:
        raise RuntimeError(f"Invalid ground keypoint indices: {ground_keypoints}")
    rotated_coords, ground_rotation, ground_translation, ground_normal = rotate_ground_sequence(
        raw_coords, ground_keypoints
    )
    id_coords = np.empty_like(raw_coords)
    for frame_index in range(frame_count):
        for track_index, identity in enumerate(identity_for_track[frame_index]):
            identity_index = identity_names.index(str(identity))
            id_coords[frame_index, identity_index] = rotated_coords[frame_index, track_index]

    if not np.isfinite(raw_coords).all() or not np.isfinite(id_coords).all():
        raise RuntimeError("3D reconstruction produced non-finite values")
    selected_reprojection_errors = np.where(
        triangulation_inlier_mask, reprojection_errors, np.nan
    )
    mean_reprojection = float(np.nanmean(selected_reprojection_errors))
    quality_passed = mean_reprojection <= args.max_mean_reprojection
    if not quality_passed and not args.diagnostic_output_on_quality_failure:
        raise RuntimeError(
            f"Mean reprojection error {mean_reprojection:.3f}px exceeds "
            f"limit {args.max_mean_reprojection:.3f}px"
        )

    pair3d = np.empty((frame_count, animal_count, camera_count, 2), dtype=np.int16)
    pair3d[..., 0] = np.arange(camera_count)[None, None, :]
    pair3d[..., 1] = selected_mapping.transpose(0, 2, 1)
    err3d = np.nanmean(selected_reprojection_errors, axis=(2, 3))
    flat_raw = raw_coords.reshape(frame_count, -1)
    flat_rotated = rotated_coords.reshape(frame_count, -1)
    flat_identity = id_coords.reshape(frame_count, -1)

    stem = args.output_stem
    np.savez_compressed(
        args.output_dir / f"{stem}-raw3d.npz",
        coords3d=flat_raw,
        coords3d_tensor=raw_coords,
        pair3d=pair3d,
        err3d=err3d,
        identity_names=np.asarray(identity_names),
    )
    np.savez_compressed(
        args.output_dir / f"{stem}-rot3d.npz",
        coords3d=flat_rotated,
        coords3d_tensor=rotated_coords,
        rotation3d=ground_rotation,
        translation3d=ground_translation,
        identity_names=np.asarray(identity_names),
    )
    np.savez_compressed(
        args.output_dir / f"{stem}-id3d.npz",
        coords3d=flat_identity,
        coords3d_tensor=id_coords,
        name3d=np.asarray(identity_names),
    )
    np.savez_compressed(
        args.output_dir / f"{stem}-reconstruction.npz",
        raw_coords3d=raw_coords,
        rotated_coords3d=rotated_coords,
        identity_coords3d=id_coords,
        reprojection_errors=reprojection_errors,
        selected_reprojection_errors=selected_reprojection_errors,
        triangulation_valid_mask=triangulation_valid_mask,
        triangulation_inlier_mask=triangulation_inlier_mask,
        linear_raw_coords3d=linear_raw_coords,
        linear_reprojection_errors=linear_reprojection_errors,
        selected_mapping=selected_mapping,
        selected_candidate=selected_candidate,
        candidate_mean_errors=candidate_mean_errors,
        evaluated_cross_view_candidate_counts=evaluated_candidate_counts,
        ground_rotation=ground_rotation,
        ground_translation=ground_translation,
        ground_normal=ground_normal,
        identity_csv_values=frame_identity,
        identity_per_camera0_track=identity_for_track,
        identity_names=np.asarray(identity_names),
        keypoint_names=np.asarray(keypoint_names),
    )

    mapping_switches = int(np.count_nonzero(np.any(np.diff(selected_mapping, axis=0) != 0, axis=(1, 2))))
    identity_switches = int(np.count_nonzero(np.any(identity_for_track[1:] != identity_for_track[:-1], axis=1)))
    reference_comparison = None
    if args.reference_id3d is not None:
        with np.load(args.reference_id3d, allow_pickle=False) as reference_payload:
            reference = np.asarray(reference_payload["coords3d"][:frame_count], dtype=float)
            if reference.ndim == 4:
                reference = reference.reshape(frame_count, -1)
        if reference.shape != flat_identity.shape:
            raise RuntimeError(f"Reference id3d shape mismatch: {reference.shape} vs {flat_identity.shape}")
        delta = flat_identity.reshape(frame_count, animal_count, keypoint_count, 3) - reference.reshape(
            frame_count, animal_count, keypoint_count, 3
        )
        distances = np.linalg.norm(delta, axis=-1)
        reference_comparison = {
            "path": str(args.reference_id3d),
            "rmse_coordinate_units": float(np.sqrt(np.mean(delta**2))),
            "median_point_distance": float(np.median(distances)),
            "p95_point_distance": float(np.percentile(distances, 95)),
            "note": "No transform was fitted to the reference result; the Python ground plane was estimated from predicted claw points",
        }
    summary = {
        "success": quality_passed,
        "quality_passed": quality_passed,
        "diagnostic_output_on_quality_failure": bool(
            args.diagnostic_output_on_quality_failure
        ),
        "max_mean_reprojection_error_pixels": args.max_mean_reprojection,
        "frame_count": frame_count,
        "camera_count": camera_count,
        "animal_count": animal_count,
        "keypoint_count": keypoint_count,
        "coords3d_shape": list(flat_identity.shape),
        "nan_count": int(np.isnan(flat_identity).sum()),
        "finite_fraction": float(np.isfinite(flat_identity).mean()),
        "raw_coordinate_range": [float(raw_coords.min()), float(raw_coords.max())],
        "rotated_coordinate_range": [float(rotated_coords.min()), float(rotated_coords.max())],
        "mean_reprojection_error_pixels": mean_reprojection,
        "median_reprojection_error_pixels": float(np.nanmedian(selected_reprojection_errors)),
        "p95_reprojection_error_pixels": float(np.nanpercentile(selected_reprojection_errors, 95)),
        "max_reprojection_error_pixels": float(np.nanmax(selected_reprojection_errors)),
        "all_valid_view_mean_reprojection_error_pixels": float(np.nanmean(reprojection_errors)),
        "all_valid_view_p95_reprojection_error_pixels": float(np.nanpercentile(reprojection_errors, 95)),
        "frames_above_50px_mean": int(np.count_nonzero(np.nanmean(selected_reprojection_errors, axis=(1, 2, 3)) > 50)),
        "triangulation_mode": args.triangulation_mode,
        "robust_reprojection_threshold_px": args.robust_reprojection_threshold_px,
        "robust_min_views": args.robust_min_views,
        "robust_changed_point_count": robust_changed_points,
        "mean_selected_view_count": float(triangulation_inlier_mask.sum(axis=-1).mean()),
        "mean_valid_view_count": float(triangulation_valid_mask.sum(axis=-1).mean()),
        "camera_matrix_order": matrix_order,
        "camera_names": camera_names,
        "cross_view_matching_mode_requested": requested_matching_mode,
        "cross_view_matching_mode_resolved": resolved_matching_mode,
        "cross_view_exhaustive_candidate_count_per_frame": exhaustive_candidate_count,
        "cross_view_final_candidate_count_per_frame": int(candidate_mean_errors.shape[1]),
        "cross_view_evaluated_candidate_count_per_frame": {
            "minimum": int(evaluated_candidate_counts.min()),
            "maximum": int(evaluated_candidate_counts.max()),
            "mean": float(evaluated_candidate_counts.mean()),
        },
        "cross_view_matching_max_exhaustive_candidates": (
            args.cross_view_matching_max_exhaustive_candidates
        ),
        "cross_view_matching_beam_width": args.cross_view_matching_beam_width,
        "cross_view_matching_min_cameras_before_prune": (
            args.cross_view_matching_min_cameras_before_prune
        ),
        "cross_view_beam_pruning_active": bool(
            resolved_matching_mode == "beam"
            and camera_count > args.cross_view_matching_min_cameras_before_prune
        ),
        "calibration_format": calibration.source_format,
        "use_distortion": calibration.use_distortion,
        "ground_keypoint_indices": ground_keypoints,
        "identity_csv_track_order": identity_track_order,
        "cross_view_mapping_switch_frames": mapping_switches,
        "camera0_corrected_identity_switch_frames": identity_switches,
        "identity_names": identity_names,
        "identity_source": str(args.corrected_identity_csv),
        "identity_source_note": args.identity_source_note,
        "rotation_method": "One fixed foot-keypoint plane fit over the complete clip, ported from reference csv2recomb3d.m; fitted floor mean shifted to Z=0",
        "ground_normal_before_rotation": ground_normal.tolist(),
        "ground_rotation": ground_rotation.tolist(),
        "ground_translation": ground_translation.tolist(),
        "reference_id3d_comparison": reference_comparison,
        "score_threshold": args.score_threshold,
        "output_files": {
            "raw3d": f"{stem}-raw3d.npz",
            "rot3d": f"{stem}-rot3d.npz",
            "id3d": f"{stem}-id3d.npz",
            "npz": f"{stem}-reconstruction.npz",
        },
    }
    (args.output_dir / f"{stem}-reconstruction-summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False))
    if not quality_passed:
        raise RuntimeError(
            f"Mean reprojection error {mean_reprojection:.3f}px exceeds "
            f"limit {args.max_mean_reprojection:.3f}px; diagnostic outputs were "
            "written with quality_passed=false"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
