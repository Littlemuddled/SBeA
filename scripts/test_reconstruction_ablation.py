#!/usr/bin/env python3
"""四组重建消融主效应与严格输出契约回归。"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy.io import savemat
from scipy.io.matlab import MatReadError


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sbea_linux.evaluation.reconstruction_ablation import (
    COMBINATIONS,
    build_reconstruction_ablation_report,
    validate_reconstruction_run,
)


def make_run(root: Path, name: str, mean: float, quality: bool) -> dict:
    target = root / name
    target.mkdir()
    outputs = {
        "raw3d": f"{name}-raw3d.mat",
        "rot3d": f"{name}-rot3d.mat",
        "id3d": f"{name}-id3d.mat",
        "npz": f"{name}-reconstruction.npz",
    }
    tensor = np.full((900, 2, 16, 3), mean, dtype=np.float64)
    flat = tensor.reshape(900, 96)
    savemat(target / outputs["raw3d"], {"coords3d": flat})
    savemat(target / outputs["rot3d"], {"coords3d": flat})
    savemat(
        target / outputs["id3d"],
        {"coords3d": flat, "name3d": np.asarray(["A1", "A2"], dtype=object)},
    )
    np.savez_compressed(
        target / outputs["npz"],
        raw_coords3d=tensor,
        rotated_coords3d=tensor,
        identity_coords3d=tensor,
    )
    summary = {
        "success": quality,
        "quality_passed": quality,
        "diagnostic_output_on_quality_failure": True,
        "frame_count": 900,
        "animal_count": 2,
        "keypoint_count": 16,
        "coords3d_shape": [900, 96],
        "nan_count": 0,
        "mean_reprojection_error_pixels": mean,
        "median_reprojection_error_pixels": mean * 0.8,
        "p95_reprojection_error_pixels": mean * 1.8,
        "max_reprojection_error_pixels": mean * 3,
        "mean_selected_view_count": 2.7,
        "output_files": outputs,
    }
    (target / f"{name}-reconstruction-summary.json").write_text(
        json.dumps(summary), encoding="utf-8"
    )
    return validate_reconstruction_run(
        name=name, output_dir=target, return_code=0 if quality else 1
    )


def main() -> int:
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        values = {
            "author_vistr__author_dlc": (12.0, True),
            "author_vistr__current_dlc": (32.0, True),
            "current_vistr__author_dlc": (72.0, True),
            "current_vistr__current_dlc": (126.0, False),
        }
        records = [make_run(root, name, *values[name]) for name in COMBINATIONS]
        report = build_reconstruction_ablation_report(records)
        assert all(record["artifact_arrays_validated"] for record in records)
        assert report["execution_success"] is True
        assert report["quality_passed"] is False
        assert report["success"] is False
        assert report["segmentation_effect_pixels"]["average"] == 77.0
        assert report["pose_effect_pixels"]["average"] == 37.0
        assert report["dominant_average_error_source"] == "segmentation"

        # 非零退出如果没有显式诊断标志，必须被判为契约违规。
        bad_name = COMBINATIONS[0]
        path = root / bad_name / f"{bad_name}-reconstruction-summary.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["success"] = False
        payload["quality_passed"] = False
        payload["diagnostic_output_on_quality_failure"] = False
        path.write_text(json.dumps(payload), encoding="utf-8")
        try:
            validate_reconstruction_run(
                name=bad_name, output_dir=root / bad_name, return_code=1
            )
        except RuntimeError:
            pass
        else:
            raise AssertionError("未声明诊断模式的失败输出不应通过")

        # 非空但不是合法MAT/NPZ的占位文件不能再通过消融契约。
        corrupt_name = COMBINATIONS[1]
        corrupt_dir = root / corrupt_name
        (corrupt_dir / f"{corrupt_name}-id3d.mat").write_bytes(b"not-a-mat")
        try:
            validate_reconstruction_run(
                name=corrupt_name, output_dir=corrupt_dir, return_code=0
            )
        except (OSError, ValueError, RuntimeError, IndexError, MatReadError):
            pass
        else:
            raise AssertionError("非空伪造id3d.mat不应通过")

        escape_name = COMBINATIONS[2]
        escape_summary = root / escape_name / f"{escape_name}-reconstruction-summary.json"
        escape_payload = json.loads(escape_summary.read_text(encoding="utf-8"))
        escape_payload["output_files"]["id3d"] = "../outside-id3d.mat"
        escape_summary.write_text(json.dumps(escape_payload), encoding="utf-8")
        try:
            validate_reconstruction_run(
                name=escape_name, output_dir=root / escape_name, return_code=0
            )
        except RuntimeError:
            pass
        else:
            raise AssertionError("目录逃逸的重建产物声明不应通过")
    print("RECONSTRUCTION_ABLATION_TEST_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
