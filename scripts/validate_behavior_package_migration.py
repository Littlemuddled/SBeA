#!/usr/bin/env python3
"""严格比较行为模块迁移前后的公开基线中间产物。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np


NPZ_FILES = [
    "social_features/social_features.npz",
    "behavior_l1/l1_movement.npz",
    "behavior_l1/l1_speed.npz",
    "behavior_l1/l1_distance.npz",
    "behavior_l2_init/l2_initial_movement.npz",
    "behavior_l2_init/l2_initial_speed.npz",
    "behavior_l2_init/l2_initial_distance.npz",
    "behavior_l2_aca/l2_movement.npz",
    "behavior_l2_aca/l2_speed.npz",
    "behavior_l2_aca/l2_distance.npz",
]

NPY_FILES = [
    "behavior_map/frame_embedding.npy",
    "behavior_map/dtak_similarity.npy",
    "behavior_map/module_embedding.npy",
]

CSV_FILES = [
    "behavior_l1/l1_segments.csv",
    "behavior_l2_aca/l2_segments.csv",
    "behavior_map/clusters.csv",
    "behavior_map/transition_edges.csv",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-stages", type=Path, required=True)
    parser.add_argument("--candidate-stages", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    return parser.parse_args()


def require_file(root: Path, relative: str) -> Path:
    """拒绝缺失或空文件，避免两个空结果被误判为一致。"""

    path = root / relative
    if not path.is_file() or path.stat().st_size == 0:
        raise RuntimeError(f"Missing non-empty comparison input: {path}")
    return path


def compare_array(left: np.ndarray, right: np.ndarray, label: str) -> dict[str, Any]:
    """要求维度、有限性和每个值完全相同，并报告最大绝对差。"""

    if left.shape != right.shape or left.dtype != right.dtype:
        raise RuntimeError(
            f"{label} metadata differs: {left.shape}/{left.dtype} vs "
            f"{right.shape}/{right.dtype}"
        )
    if np.issubdtype(left.dtype, np.number):
        if not np.isfinite(left).all() or not np.isfinite(right).all():
            raise RuntimeError(f"{label} contains NaN or Inf")
        difference = float(
            np.max(np.abs(left.astype(np.float64) - right.astype(np.float64)))
        ) if left.size else 0.0
    else:
        difference = 0.0 if np.array_equal(left, right) else float("inf")
    if not np.array_equal(left, right):
        raise RuntimeError(f"{label} differs; maximum_absolute_difference={difference}")
    return {
        "shape": list(left.shape),
        "dtype": str(left.dtype),
        "maximum_absolute_difference": difference,
    }


def main() -> int:
    args = parse_args()
    comparisons: dict[str, Any] = {}

    for relative in NPZ_FILES:
        baseline_path = require_file(args.baseline_stages, relative)
        candidate_path = require_file(args.candidate_stages, relative)
        with np.load(baseline_path) as baseline, np.load(candidate_path) as candidate:
            if set(baseline.files) != set(candidate.files):
                raise RuntimeError(f"{relative} array keys differ")
            comparisons[relative] = {
                key: compare_array(baseline[key], candidate[key], f"{relative}:{key}")
                for key in sorted(baseline.files)
            }

    for relative in NPY_FILES:
        baseline = np.load(require_file(args.baseline_stages, relative))
        candidate = np.load(require_file(args.candidate_stages, relative))
        comparisons[relative] = compare_array(baseline, candidate, relative)

    for relative in CSV_FILES:
        baseline = require_file(args.baseline_stages, relative).read_bytes()
        candidate = require_file(args.candidate_stages, relative).read_bytes()
        if baseline != candidate:
            raise RuntimeError(f"CSV differs after behavior package migration: {relative}")
        comparisons[relative] = {"identical_bytes": True, "size_bytes": len(baseline)}

    payload = {
        "success": True,
        "baseline_stages": str(args.baseline_stages),
        "candidate_stages": str(args.candidate_stages),
        "npz_file_count": len(NPZ_FILES),
        "npy_file_count": len(NPY_FILES),
        "csv_file_count": len(CSV_FILES),
        "all_numeric_arrays_exact": True,
        "all_csv_files_exact": True,
        "comparisons": comparisons,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output_json.with_suffix(args.output_json.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(args.output_json)
    print(json.dumps({key: payload[key] for key in (
        "success", "npz_file_count", "npy_file_count", "csv_file_count",
        "all_numeric_arrays_exact", "all_csv_files_exact",
    )}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
