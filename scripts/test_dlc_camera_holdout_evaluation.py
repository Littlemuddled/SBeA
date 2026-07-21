#!/usr/bin/env python3
"""DLC相机留出指标和可视化的纯CPU回归测试。"""

from __future__ import annotations

import tempfile
from pathlib import Path

import cv2
import numpy as np

from sbea_linux.evaluation.dlc_holdout import (
    _write_error_figure,
    _write_overlay_montage,
    calculate_pose_metrics,
)
from sbea_linux.inference.dlc_tensorflow import decode_dlc_predictions


def main() -> int:
    names = ["nose", "tail"]
    ground_truth = np.asarray(
        [
            [[10, 10], [20, 20]],
            [[11, 10], [np.nan, np.nan]],
            [[12, 10], [22, 20]],
        ],
        dtype=np.float64,
    )
    predictions = np.asarray(
        [
            [[13, 14, 0.9], [20, 20, 0.2]],
            [[11, 10, 0.8], [5, 5, 0.9]],
            [[12, 10, 0.7], [25, 24, 0.95]],
        ],
        dtype=np.float64,
    )
    metrics, errors = calculate_pose_metrics(
        ground_truth=ground_truth,
        predictions=predictions,
        keypoint_names=names,
        pcutoff=0.6,
    )
    assert metrics["valid_label_count"] == 5
    assert metrics["missing_label_count"] == 1
    assert abs(metrics["mean_error_px"] - 2.0) < 1e-12
    assert abs(metrics["pcutoff_coverage"] - 0.8) < 1e-12
    assert metrics["per_keypoint"][0]["valid_count"] == 3

    logits = np.full((1, 2, 2, 1), -10.0, dtype=np.float32)
    logits[0, 1, 1, 0] = 10.0
    decoded = decode_dlc_predictions(
        logits,
        np.zeros((1, 2, 2, 2), dtype=np.float32),
        np.asarray([[0, 0, 320, 320]], dtype=np.float32),
        320,
        7.2801,
        1,
    )
    assert np.allclose(decoded[0, 0, :2], [240, 240])
    assert decoded[0, 0, 2] > 0.99

    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        paths = []
        for index in range(3):
            path = root / f"image{index}.png"
            assert cv2.imwrite(str(path), np.full((64, 64, 3), 60, dtype=np.uint8))
            paths.append(path)
        valid = np.isfinite(ground_truth).all(axis=-1)
        figure = root / "error.png"
        montage = root / "montage.jpg"
        _write_error_figure(errors=errors, valid=valid, metrics=metrics, output=figure)
        count = _write_overlay_montage(
            image_paths=paths,
            ground_truth=ground_truth,
            predictions=predictions,
            errors=errors,
            output=montage,
        )
        assert count == 3
        assert cv2.imread(str(figure)) is not None
        assert cv2.imread(str(montage)) is not None
    print("dlc_camera_holdout_evaluation_test=passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

