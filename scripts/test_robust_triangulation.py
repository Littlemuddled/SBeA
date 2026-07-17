#!/usr/bin/env python3
"""Deterministic synthetic regression for robust multi-view subset triangulation."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sbea_linux.calibration import MultiCameraCalibration
from scripts.reconstruct_official_30s import (
    reconstruct_mapping,
    reconstruct_mapping_robust,
)


def projection(camera_center: np.ndarray) -> np.ndarray:
    intrinsic = np.asarray([[800.0, 0.0, 640.0], [0.0, 800.0, 480.0], [0.0, 0.0, 1.0]])
    return intrinsic @ np.c_[np.eye(3), -camera_center]


def main() -> int:
    centers = np.asarray(
        [[-120.0, 0.0, 0.0], [0.0, 0.0, 0.0], [120.0, 0.0, 0.0], [0.0, 120.0, 0.0]]
    )
    matrices = np.stack([projection(center) for center in centers])
    calibration = MultiCameraCalibration(
        projection=matrices, source_format="synthetic", use_distortion=False
    )
    expected = np.asarray([15.0, 20.0, 1000.0])
    observations = np.stack(
        [calibration.project_point(expected, camera) for camera in range(4)]
    )
    observations += np.asarray([[0.1, -0.1], [-0.1, 0.1], [0.05, 0.05], [-0.05, -0.05]])
    observations[0] += np.asarray([120.0, -80.0])
    points = np.empty((4, 1, 1, 3), dtype=np.float64)
    points[:, 0, 0, :2] = observations
    points[:, 0, 0, 2] = 1.0
    mapping = np.zeros((4, 1), dtype=np.int16)
    linear, _ = reconstruct_mapping(points, points, calibration, mapping, 0.5)
    robust, errors, valid, inliers, changed = reconstruct_mapping_robust(
        points,
        points,
        calibration,
        mapping,
        score_threshold=0.5,
        reprojection_threshold=5.0,
        minimum_views=2,
    )
    linear_error = float(np.linalg.norm(linear[0, 0] - expected))
    robust_error = float(np.linalg.norm(robust[0, 0] - expected))
    summary = {
        "linear_3d_error": linear_error,
        "robust_3d_error": robust_error,
        "valid_views": np.flatnonzero(valid[0, 0]).tolist(),
        "inlier_views": np.flatnonzero(inliers[0, 0]).tolist(),
        "changed_points": changed,
        "all_valid_reprojection_errors": errors[0, 0].tolist(),
    }
    print(json.dumps(summary))
    if not (
        robust_error < 0.5
        and robust_error < linear_error / 20
        and changed == 1
        and valid[0, 0].sum() == 4
        and inliers[0, 0].sum() == 3
        and not inliers[0, 0, 0]
    ):
        raise RuntimeError(f"Robust triangulation regression failed: {summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
