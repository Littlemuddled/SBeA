#!/usr/bin/env python3
"""Synthetic numerical test for OpenCV YAML distortion-aware reconstruction."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sbea_linux.calibration import load_calibration


def dlt(observations: np.ndarray, projection: np.ndarray) -> np.ndarray:
    rows = []
    for (x, y), matrix in zip(observations, projection):
        rows.extend((x * matrix[2] - matrix[0], y * matrix[2] - matrix[1]))
    _, _, vh = np.linalg.svd(np.asarray(rows))
    return vh[-1, :3] / vh[-1, 3]


def opencv_matrix(value: np.ndarray) -> str:
    flat = ", ".join(f"{number:.17g}" for number in value.reshape(-1))
    return (
        f"!!opencv-matrix {{rows: {value.shape[0]}, cols: {value.shape[1]}, "
        f"dt: d, data: [{flat}]}}"
    )


def main() -> int:
    intrinsic = np.asarray([[800.0, 0.0, 320.0], [0.0, 805.0, 240.0], [0.0, 0.0, 1.0]])
    rotations = [np.eye(3), cv2.Rodrigues(np.asarray([0.0, 0.04, 0.0]))[0]]
    translations = [np.zeros(3), np.asarray([-1.1, 0.03, 0.02])]
    distortions = [
        np.asarray([0.12, -0.035, 0.001, -0.002, 0.008]),
        np.asarray([0.09, -0.025, -0.001, 0.0015, 0.005]),
    ]
    lines = ["%YAML:1.0", "---", "cameras:"]
    for rotation, translation, distortion in zip(rotations, translations, distortions):
        lines.extend(
            [
                f"  - K: {opencv_matrix(intrinsic)}",
                f"    R: {opencv_matrix(rotation)}",
                "    t: [" + ", ".join(map(str, translation)) + "]",
                "    dist_coeffs: [" + ", ".join(map(str, distortion)) + "]",
            ]
        )
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "calibration.yaml"
        path.write_text("\n".join(lines), encoding="utf-8")
        calibration = load_calibration(
            path, "opencv_yaml", camera_order=[0, 1], use_distortion=True
        )

    expected = np.asarray([0.35, -0.22, 4.8])
    distorted = []
    for rotation, translation, distortion in zip(rotations, translations, distortions):
        rotation_vector, _ = cv2.Rodrigues(rotation)
        pixels, _ = cv2.projectPoints(
            expected.reshape(1, 3), rotation_vector, translation, intrinsic, distortion
        )
        distorted.append(pixels.reshape(2))
    distorted = np.asarray(distorted)
    corrected = calibration.undistort_observations(distorted)
    reconstructed = dlt(corrected, calibration.projection)
    point_error = float(np.linalg.norm(reconstructed - expected))
    reprojection_error = float(
        max(
            np.linalg.norm(calibration.project_point(reconstructed, camera) - distorted[camera])
            for camera in range(2)
        )
    )
    if point_error > 1e-9 or reprojection_error > 1e-7:
        raise RuntimeError(
            f"OpenCV calibration numerical mismatch: {point_error=}, {reprojection_error=}"
        )
    result = {
        "success": True,
        "camera_count": calibration.camera_count,
        "source_format": calibration.source_format,
        "use_distortion": calibration.use_distortion,
        "point_error": point_error,
        "maximum_reprojection_error_pixels": reprojection_error,
    }
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
