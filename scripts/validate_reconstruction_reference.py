#!/usr/bin/env python3
"""验证参考重建结果的语义一致性。

CUDA/TensorFlow 推理可能因为并行归约顺序产生少量浮点差异，因此不能把整个
NPZ 文件的字节 SHA 当作唯一正确性条件。本脚本仍记录两份文件的 SHA，但把
真正的门禁放在数组结构、跨视角映射、候选选择和像素级几何差异上。
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load(path: Path) -> np.lib.npyio.NpzFile:
    # 参考包包含字符串和身份对象数组；文件来自本项目受信任的本地输出目录。
    return np.load(path, allow_pickle=True)


def validate_reference(
    *, current_npz: Path, canonical_npz: Path, current_summary: Path, canonical_summary: Path
) -> dict[str, Any]:
    for path in (current_npz, canonical_npz, current_summary, canonical_summary):
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(path)

    current = _load(current_npz)
    canonical = _load(canonical_npz)
    if set(current.files) != set(canonical.files):
        raise RuntimeError(
            f"NPZ键集合不同: current={sorted(current.files)} canonical={sorted(canonical.files)}"
        )

    exact_keys = (
        "selected_mapping",
        "selected_candidate",
        "evaluated_cross_view_candidate_counts",
        "identity_names",
        "keypoint_names",
    )
    exact_checks: dict[str, bool] = {}
    for key in exact_keys:
        if current[key].shape != canonical[key].shape:
            raise RuntimeError(f"参考数组形状不同: {key} {current[key].shape} vs {canonical[key].shape}")
        exact_checks[key] = bool(np.array_equal(current[key], canonical[key]))
        if not exact_checks[key]:
            raise RuntimeError(f"参考离散数组不同: {key}")

    # 极少数边界点可能因GPU浮点舍入改变一个有效/内点标志；要求差异比例极低，
    # 同时记录计数，避免把整段轨迹漂移误判为可接受。
    mask_checks: dict[str, Any] = {}
    for key in ("triangulation_valid_mask", "triangulation_inlier_mask"):
        if current[key].shape != canonical[key].shape:
            raise RuntimeError(f"参考掩码形状不同: {key}")
        differing = int(np.sum(current[key] != canonical[key]))
        fraction = differing / max(1, current[key].size)
        if fraction > 0.001:
            raise RuntimeError(f"参考掩码漂移超过0.1%: {key} differing={differing}")
        mask_checks[key] = {
            "differing_count": differing,
            "size": int(current[key].size),
            "current_true_count": int(np.sum(current[key])),
            "canonical_true_count": int(np.sum(canonical[key])),
        }

    numeric_keys = ("raw_coords3d", "rotated_coords3d", "identity_coords3d", "reprojection_errors")
    max_abs_deltas: dict[str, float] = {}
    max_allowed = {
        "raw_coords3d": 10.0,
        "rotated_coords3d": 10.0,
        "identity_coords3d": 10.0,
        "reprojection_errors": 20.0,
    }
    for key in numeric_keys:
        if current[key].shape != canonical[key].shape:
            raise RuntimeError(f"参考数值数组形状不同: {key}")
        current_finite = np.isfinite(current[key])
        canonical_finite = np.isfinite(canonical[key])
        finite_mask_delta = int(np.sum(current_finite != canonical_finite))
        if finite_mask_delta / max(1, current[key].size) > 0.001:
            raise RuntimeError(f"参考有限值掩码漂移超过0.1%: {key}")
        common_finite = current_finite & canonical_finite
        if not np.any(common_finite):
            raise RuntimeError(f"参考数组无共同有限值: {key}")
        delta = float(np.max(np.abs(current[key][common_finite] - canonical[key][common_finite])))
        max_abs_deltas[key] = delta
        if delta > max_allowed[key]:
            raise RuntimeError(
                f"参考数值漂移超过{key}阈值: {delta:.6f} > {max_allowed[key]:.6f}"
            )

    current_meta = json.loads(current_summary.read_text(encoding="utf-8"))
    canonical_meta = json.loads(canonical_summary.read_text(encoding="utf-8"))
    metric_keys = (
        "mean_reprojection_error_pixels",
        "all_valid_view_mean_reprojection_error_pixels",
        "p95_reprojection_error_pixels",
        "max_reprojection_error_pixels",
    )
    metric_deltas: dict[str, float] = {}
    for key in metric_keys:
        current_value = float(current_meta[key])
        canonical_value = float(canonical_meta[key])
        delta = abs(current_value - canonical_value)
        metric_deltas[key] = delta
        if delta > 0.5:
            raise RuntimeError(f"参考重投影指标漂移超过0.5px: {key} delta={delta:.6f}")

    for key in ("frame_count", "camera_count", "animal_count", "keypoint_count", "coords3d_shape"):
        if current_meta.get(key) != canonical_meta.get(key):
            raise RuntimeError(f"参考摘要结构不同: {key}")
    if int(current_meta.get("frames_above_50px_mean", -1)) != int(canonical_meta.get("frames_above_50px_mean", -2)):
        raise RuntimeError("参考高误差帧数量不同")

    return {
        "success": True,
        "current_npz": str(current_npz),
        "canonical_npz": str(canonical_npz),
        "current_sha256": _sha256(current_npz),
        "canonical_sha256": _sha256(canonical_npz),
        "exact_array_checks": exact_checks,
        "mask_checks": mask_checks,
        "max_abs_deltas": max_abs_deltas,
        "metric_deltas_px": metric_deltas,
        "thresholds": {"coords_px": 10.0, "reprojection_array_px": 20.0, "summary_metric_px": 0.5},
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--current-npz", type=Path, required=True)
    parser.add_argument("--canonical-npz", type=Path, required=True)
    parser.add_argument("--current-summary", type=Path, required=True)
    parser.add_argument("--canonical-summary", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    args = parser.parse_args()
    report = validate_reference(
        current_npz=args.current_npz.resolve(),
        canonical_npz=args.canonical_npz.resolve(),
        current_summary=args.current_summary.resolve(),
        canonical_summary=args.canonical_summary.resolve(),
    )
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
