"""比较同一录像两次行为切分/图谱的稳定性。

最终行为簇的数字标签可以任意置换，因此不能直接计算逐帧相等率。本模块使用对标签置换
不敏感的ARI/NMI，并分别比较L2模块边界和最终行为转换边界。这样既能发现上游切分不稳，
也能发现DTAK/UMAP/密度聚类在随机种子变化后把相同帧分到不同簇。
"""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
from typing import Any

import cv2
import matplotlib
import numpy as np
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.metrics.cluster import contingency_matrix

from sbea_linux.behavior.cluster_io import read_cluster_timeline

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402


def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def boundary_metrics(
    left: np.ndarray, right: np.ndarray, *, tolerance_frames: int
) -> dict[str, Any]:
    """对边界做一对一容差匹配，避免一个预测边界重复命中多个真边界。"""

    if tolerance_frames < 0:
        raise ValueError("tolerance_frames must be non-negative")
    left_values = np.asarray(left, dtype=np.int64)
    right_values = np.asarray(right, dtype=np.int64)
    candidates = sorted(
        (
            (abs(int(lvalue) - int(rvalue)), lindex, rindex)
            for lindex, lvalue in enumerate(left_values)
            for rindex, rvalue in enumerate(right_values)
            if abs(int(lvalue) - int(rvalue)) <= tolerance_frames
        ),
        key=lambda item: (item[0], item[1], item[2]),
    )
    used_left: set[int] = set()
    used_right: set[int] = set()
    matches = []
    for distance, lindex, rindex in candidates:
        if lindex in used_left or rindex in used_right:
            continue
        used_left.add(lindex)
        used_right.add(rindex)
        matches.append(
            {
                "left_frame": int(left_values[lindex]),
                "right_frame": int(right_values[rindex]),
                "absolute_difference_frames": int(distance),
            }
        )
    match_count = len(matches)
    precision = match_count / len(right_values) if len(right_values) else float(len(left_values) == 0)
    recall = match_count / len(left_values) if len(left_values) else float(len(right_values) == 0)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "left_count": int(len(left_values)),
        "right_count": int(len(right_values)),
        "match_count": match_count,
        "tolerance_frames": int(tolerance_frames),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "matches": matches,
    }


def compare_behavior_clusterings(
    *,
    left_clusters: Path,
    right_clusters: Path,
    output_dir: Path,
    left_name: str = "run_a",
    right_name: str = "run_b",
    boundary_tolerance_frames: int = 3,
    minimum_adjusted_rand_index: float = 0.8,
    minimum_module_boundary_f1: float = 0.9,
    minimum_transition_boundary_f1: float = 0.8,
) -> dict[str, Any]:
    """计算逐帧聚类和两级边界稳定性，并输出CSV、JSON和总览图。"""

    for name, value in (
        ("minimum_adjusted_rand_index", minimum_adjusted_rand_index),
        ("minimum_module_boundary_f1", minimum_module_boundary_f1),
        ("minimum_transition_boundary_f1", minimum_transition_boundary_f1),
    ):
        if not 0 <= value <= 1:
            raise ValueError(f"{name} must be in [0,1]")
    if not left_name.strip() or not right_name.strip() or left_name == right_name:
        raise ValueError("left_name/right_name must be non-empty and different")
    left = read_cluster_timeline(left_clusters)
    right = read_cluster_timeline(right_clusters)
    if left["frame_labels"].shape != right["frame_labels"].shape:
        raise RuntimeError(
            "行为稳定性比较要求同一帧区间: "
            f"{left['frame_labels'].shape} != {right['frame_labels'].shape}"
        )
    left_labels = left["frame_labels"]
    right_labels = right["frame_labels"]
    ari = float(adjusted_rand_score(left_labels, right_labels))
    nmi = float(normalized_mutual_info_score(left_labels, right_labels))
    module_boundaries = boundary_metrics(
        left["module_boundaries"], right["module_boundaries"],
        tolerance_frames=boundary_tolerance_frames,
    )
    transition_boundaries = boundary_metrics(
        left["transition_boundaries"], right["transition_boundaries"],
        tolerance_frames=boundary_tolerance_frames,
    )
    checks = [
        {
            "name": "frame_adjusted_rand_index",
            "measured": ari,
            "threshold": minimum_adjusted_rand_index,
            "passed": ari >= minimum_adjusted_rand_index,
        },
        {
            "name": "module_boundary_f1",
            "measured": module_boundaries["f1"],
            "threshold": minimum_module_boundary_f1,
            "passed": module_boundaries["f1"] >= minimum_module_boundary_f1,
        },
        {
            "name": "behavior_transition_boundary_f1",
            "measured": transition_boundaries["f1"],
            "threshold": minimum_transition_boundary_f1,
            "passed": transition_boundaries["f1"] >= minimum_transition_boundary_f1,
        },
    ]
    quality_passed = all(check["passed"] for check in checks)
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    frame_csv = output_dir / "behavior_frame_label_comparison.csv"
    with frame_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["frame", f"{left_name}_cluster", f"{right_name}_cluster"])
        writer.writerows(
            (index, int(left_labels[index]), int(right_labels[index]))
            for index in range(len(left_labels))
        )

    left_unique = np.unique(left_labels)
    right_unique = np.unique(right_labels)
    contingency = contingency_matrix(left_labels, right_labels, sparse=False)
    normalized = contingency / max(float(contingency.sum()), 1.0)
    figure = plt.figure(figsize=(15, 9), constrained_layout=True)
    grid = figure.add_gridspec(3, 2, height_ratios=[1, 1, 2.4])
    first = figure.add_subplot(grid[0, :])
    first.imshow(left_labels[None, :], aspect="auto", cmap="turbo", interpolation="nearest")
    first.set_title(f"{left_name}: frame-level behavior clusters")
    first.set_yticks([])
    second = figure.add_subplot(grid[1, :])
    second.imshow(right_labels[None, :], aspect="auto", cmap="turbo", interpolation="nearest")
    second.set_title(f"{right_name}: frame-level behavior clusters")
    second.set_yticks([])
    heatmap = figure.add_subplot(grid[2, 0])
    image = heatmap.imshow(normalized, cmap="Blues", aspect="auto")
    heatmap.set_xticks(np.arange(len(right_unique)), right_unique)
    heatmap.set_yticks(np.arange(len(left_unique)), left_unique)
    heatmap.set_xlabel(right_name)
    heatmap.set_ylabel(left_name)
    heatmap.set_title("Frame contingency fraction")
    figure.colorbar(image, ax=heatmap)
    metrics = figure.add_subplot(grid[2, 1])
    metric_names = ["ARI", "NMI", "module boundary F1", "transition boundary F1"]
    metric_values = [ari, nmi, module_boundaries["f1"], transition_boundaries["f1"]]
    metrics.barh(np.arange(4), metric_values, color=["#4c78a8", "#72b7b2", "#f58518", "#e45756"])
    metrics.set_yticks(np.arange(4), metric_names)
    metrics.set_xlim(0, 1)
    metrics.grid(axis="x", alpha=0.25)
    metrics.set_title(f"Stability quality gate: {'PASS' if quality_passed else 'FAIL'}")
    for index, value in enumerate(metric_values):
        metrics.text(value, index, f" {value:.3f}", va="center")
    image_path = output_dir / "behavior_stability_overview.png"
    figure.savefig(image_path, dpi=180)
    plt.close(figure)
    decoded = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if decoded is None or decoded.size == 0 or float(decoded.std()) < 1e-3:
        raise RuntimeError(f"行为稳定性总览图无法解码或为空: {image_path}")

    report = {
        "execution_completed": True,
        "success": quality_passed,
        "quality_passed": quality_passed,
        "comparison_scope": "same_frames_repeated_behavior_pipeline_or_random_seed",
        "label_permutation_invariant": True,
        "left": {
            "name": left_name,
            "clusters_csv": str(left["path"]),
            "sha256": left["sha256"],
            "size_bytes": left["size_bytes"],
            "module_count": int(len(left["module_labels"])),
            "cluster_count": int(len(np.unique(left_labels))),
        },
        "right": {
            "name": right_name,
            "clusters_csv": str(right["path"]),
            "sha256": right["sha256"],
            "size_bytes": right["size_bytes"],
            "module_count": int(len(right["module_labels"])),
            "cluster_count": int(len(np.unique(right_labels))),
        },
        "frame_count": int(len(left_labels)),
        "adjusted_rand_index": ari,
        "normalized_mutual_information": nmi,
        "module_boundary_metrics": module_boundaries,
        "behavior_transition_boundary_metrics": transition_boundaries,
        "quality_checks": checks,
        "output_files": [str(frame_csv), str(image_path)],
    }
    _atomic_json(output_dir / "behavior_stability_report.json", report)
    return report
