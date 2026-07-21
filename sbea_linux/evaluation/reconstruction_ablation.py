"""作者/当前 VisTR 与 DLC 的二因素重建消融汇总。"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from scipy.io import loadmat


COMBINATIONS = (
    "author_vistr__author_dlc",
    "author_vistr__current_dlc",
    "current_vistr__author_dlc",
    "current_vistr__current_dlc",
)


def validate_reconstruction_run(
    *, name: str, output_dir: Path, return_code: int
) -> dict[str, Any]:
    """验证成功或显式诊断失败的重建契约，并返回统一指标记录。"""

    if name not in COMBINATIONS:
        raise ValueError(f"Unknown reconstruction ablation combination: {name}")
    summary_path = output_dir / f"{name}-reconstruction-summary.json"
    if not summary_path.is_file() or summary_path.stat().st_size == 0:
        raise RuntimeError(f"重建摘要缺失: {summary_path}")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    quality_passed = summary.get("quality_passed") is True
    if summary.get("success") is not quality_passed:
        raise RuntimeError(f"重建success与quality_passed不一致: {summary_path}")
    if return_code == 0 and not quality_passed:
        raise RuntimeError("质量失败的重建不应返回0")
    if return_code != 0 and (
        quality_passed
        or summary.get("diagnostic_output_on_quality_failure") is not True
    ):
        raise RuntimeError("非零重建必须是显式启用诊断输出的质量失败")
    expected_frames = 900
    expected_animals = 2
    expected_keypoints = 16
    expected_flat_shape = [expected_frames, expected_animals * expected_keypoints * 3]
    if (
        int(summary.get("frame_count", -1)) != expected_frames
        or int(summary.get("animal_count", -1)) != expected_animals
        or int(summary.get("keypoint_count", -1)) != expected_keypoints
        or summary.get("coords3d_shape") != expected_flat_shape
    ):
        raise RuntimeError(
            "重建摘要维度错误: "
            f"frames={summary.get('frame_count')} animals={summary.get('animal_count')} "
            f"keypoints={summary.get('keypoint_count')} "
            f"shape={summary.get('coords3d_shape')}"
        )
    if int(summary.get("nan_count", -1)) != 0:
        raise RuntimeError("消融重建含NaN")
    output_files = summary.get("output_files")
    if not isinstance(output_files, dict) or set(output_files) != {
        "raw3d", "rot3d", "id3d", "npz"
    }:
        raise RuntimeError("重建输出声明不完整")
    resolved_output_dir = output_dir.resolve()
    for relative in output_files.values():
        if Path(relative).is_absolute():
            raise RuntimeError(f"重建输出不能声明绝对路径: {relative}")
        path = (resolved_output_dir / relative).resolve()
        try:
            path.relative_to(resolved_output_dir)
        except ValueError as error:
            raise RuntimeError(f"重建输出逃逸当前目录: {relative}") from error
        if not path.is_file() or path.stat().st_size == 0:
            raise RuntimeError(f"重建输出缺失或为空: {path}")

    # 不相信摘要中的shape/NaN声明，直接解析四个科学数据文件并交叉核对。
    npz_path = resolved_output_dir / output_files["npz"]
    with np.load(npz_path, allow_pickle=False) as payload:
        required_npz = {"raw_coords3d", "rotated_coords3d", "identity_coords3d"}
        if not required_npz.issubset(payload.files):
            raise RuntimeError(f"重建NPZ缺少坐标数组: {npz_path}")
        npz_coords = {
            key: np.asarray(payload[key], dtype=np.float64)
            for key in required_npz
        }
    expected_tensor_shape = (
        expected_frames,
        expected_animals,
        expected_keypoints,
        3,
    )
    if any(value.shape != expected_tensor_shape for value in npz_coords.values()):
        shapes = {key: list(value.shape) for key, value in npz_coords.items()}
        raise RuntimeError(f"重建NPZ坐标shape错误: {shapes}")
    if any(not np.isfinite(value).all() for value in npz_coords.values()):
        raise RuntimeError("重建NPZ坐标含NaN或无穷值")

    mat_keys = {
        "raw3d": "raw_coords3d",
        "rot3d": "rotated_coords3d",
        "id3d": "identity_coords3d",
    }
    for artifact, npz_key in mat_keys.items():
        mat_path = resolved_output_dir / output_files[artifact]
        mat = loadmat(mat_path)
        if "coords3d" not in mat:
            raise RuntimeError(f"重建MAT缺少coords3d: {mat_path}")
        coords = np.asarray(mat["coords3d"], dtype=np.float64)
        if list(coords.shape) != expected_flat_shape or not np.isfinite(coords).all():
            raise RuntimeError(f"重建MAT坐标无效: {mat_path} shape={coords.shape}")
        flattened = npz_coords[npz_key].reshape(expected_flat_shape)
        if not np.array_equal(coords, flattened):
            raise RuntimeError(f"重建MAT与NPZ坐标不一致: {artifact}")
        if artifact == "id3d":
            names = np.asarray(mat.get("name3d", []), dtype=object).reshape(-1)
            if names.size != expected_animals:
                raise RuntimeError(f"id3d.mat身份名数量错误: {names.size}")
    metrics = {}
    for key in (
        "mean_reprojection_error_pixels",
        "median_reprojection_error_pixels",
        "p95_reprojection_error_pixels",
        "max_reprojection_error_pixels",
        "mean_selected_view_count",
    ):
        value = summary.get(key)
        if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise RuntimeError(f"重建指标{key}缺失或非有限")
        metrics[key] = float(value)
    return {
        "name": name,
        "execution_validated": True,
        "return_code": int(return_code),
        "quality_passed": quality_passed,
        "summary": str(summary_path),
        "metrics": metrics,
        "output_files": {
            key: str(resolved_output_dir / value)
            for key, value in output_files.items()
        },
        "artifact_arrays_validated": True,
    }


def build_reconstruction_ablation_report(
    records: Iterable[dict[str, Any]],
) -> dict[str, Any]:
    """生成二因素主效应；正值表示相对组合的重投影误差变差。"""

    by_name = {str(record["name"]): dict(record) for record in records}
    if set(by_name) != set(COMBINATIONS):
        raise ValueError(
            f"Ablation requires exactly {list(COMBINATIONS)}, got {sorted(by_name)}"
        )
    if not all(record.get("execution_validated") is True for record in by_name.values()):
        raise ValueError("Every ablation record must be execution-validated")

    def mean(name: str) -> float:
        return float(by_name[name]["metrics"]["mean_reprojection_error_pixels"])

    aa = mean("author_vistr__author_dlc")
    ac = mean("author_vistr__current_dlc")
    ca = mean("current_vistr__author_dlc")
    cc = mean("current_vistr__current_dlc")
    segmentation_effects = {
        "with_author_dlc": ca - aa,
        "with_current_dlc": cc - ac,
    }
    pose_effects = {
        "with_author_vistr": ac - aa,
        "with_current_vistr": cc - ca,
    }
    average_segmentation = sum(segmentation_effects.values()) / 2.0
    average_pose = sum(pose_effects.values()) / 2.0
    dominant = (
        "segmentation"
        if average_segmentation > average_pose
        else "pose"
        if average_pose > average_segmentation
        else "tie"
    )
    quality_passed = all(record["quality_passed"] for record in by_name.values())
    return {
        "success": quality_passed,
        "execution_success": True,
        "quality_passed": quality_passed,
        "factor_design": "2x2 author/current VisTR x author/current DLC",
        "metric_direction": "lower reprojection error is better",
        "records": [by_name[name] for name in COMBINATIONS],
        "mean_reprojection_error_pixels": {name: mean(name) for name in COMBINATIONS},
        "segmentation_effect_pixels": {
            **segmentation_effects,
            "average": average_segmentation,
        },
        "pose_effect_pixels": {**pose_effects, "average": average_pose},
        "dominant_average_error_source": dominant,
    }
