"""按训练相机内部验证误差选择 DLC 快照，不接触外部留出相机。"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import yaml

from sbea_linux.training.dlc_checkpoint import checkpoint_files, sorted_snapshot_prefixes

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402


def select_dlc_snapshot(
    *,
    evaluation_summary: Path,
    config: Path,
    output_root: Path,
    metric: str = "Test error(px)",
    update_config: bool = False,
) -> dict[str, Any]:
    """选择内部验证误差最低的快照并生成审计表和曲线。"""

    evaluation_summary = evaluation_summary.resolve()
    config = config.resolve()
    output_root = output_root.resolve()
    payload = json.loads(evaluation_summary.read_text(encoding="utf-8"))
    if payload.get("success") is not True:
        raise RuntimeError(f"DLC evaluation is not successful: {evaluation_summary}")
    if payload.get("evaluation_method") != "deeplabcut.evaluate_network":
        raise RuntimeError("DLC selection input was not produced by evaluate_network")
    if Path(str(payload.get("config", ""))).resolve() != config:
        raise RuntimeError("DLC evaluation config differs from selection config")
    rows = payload.get("all_metrics")
    if not isinstance(rows, list) or not rows:
        raise RuntimeError(f"DLC evaluation has no all_metrics: {evaluation_summary}")
    if int(payload.get("evaluated_snapshot_count", -1)) != len(rows):
        raise RuntimeError("DLC evaluated snapshot count differs from all_metrics")
    pose_configs = list(config.parent.glob("dlc-models/iteration-*/**/train/pose_cfg.yaml"))
    if len(pose_configs) != 1:
        raise RuntimeError(f"Expected one DLC train pose config, found {pose_configs}")
    train_root = pose_configs[0].parent
    prefixes = sorted_snapshot_prefixes(train_root.glob("snapshot-*.index"))
    if not prefixes:
        raise RuntimeError(f"No DLC snapshots found under {train_root}")
    iteration_to_prefix = {int(path.name.split("-")[-1]): path for path in prefixes}

    normalized: list[dict[str, Any]] = []
    seen_iterations: set[int] = set()
    for row in rows:
        iteration = int(float(row.get("Training iterations:")))
        value = float(row.get(metric))
        if not np.isfinite(value):
            raise RuntimeError(f"Non-finite DLC selection metric at {iteration}: {value}")
        if iteration in seen_iterations:
            raise RuntimeError(f"Duplicate DLC evaluation iteration: {iteration}")
        if iteration not in iteration_to_prefix:
            raise RuntimeError(f"DLC evaluation references missing snapshot-{iteration}")
        prefix = iteration_to_prefix[iteration]
        checkpoint_files(prefix, require_meta=True)
        record = dict(row)
        record["checkpoint_prefix"] = str(prefix)
        record["selection_metric"] = value
        normalized.append(record)
        seen_iterations.add(iteration)
    if seen_iterations != set(iteration_to_prefix):
        missing = sorted(set(iteration_to_prefix) - seen_iterations)
        raise RuntimeError(f"Not every DLC snapshot was evaluated; missing iterations={missing}")

    best = min(normalized, key=lambda row: (row["selection_metric"], row["Training iterations:"]))
    selected_iteration = int(float(best["Training iterations:"]))
    selected_prefix = iteration_to_prefix[selected_iteration]
    selected_index = prefixes.index(selected_prefix)
    output_root.mkdir(parents=True, exist_ok=True)
    table_path = output_root / "dlc_snapshot_selection.csv"
    columns = list(normalized[0])
    with table_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(normalized)

    figure, axis = plt.subplots(figsize=(11, 5), constrained_layout=True)
    iterations = [int(float(row["Training iterations:"])) for row in normalized]
    values = [row["selection_metric"] for row in normalized]
    axis.plot(iterations, values, marker="o", linewidth=1.8)
    axis.scatter([selected_iteration], [best["selection_metric"]], color="red", s=80, zorder=4)
    axis.set_xlabel("Training iteration")
    axis.set_ylabel(metric)
    axis.set_title("DLC snapshot selection on train-camera internal validation")
    axis.grid(alpha=0.25)
    figure_path = output_root / "dlc_snapshot_selection.png"
    figure.savefig(figure_path, dpi=180)
    plt.close(figure)

    if update_config:
        config_payload = yaml.safe_load(config.read_text(encoding="utf-8"))
        config_payload["snapshotindex"] = selected_index
        config.write_text(
            yaml.safe_dump(config_payload, sort_keys=False, allow_unicode=True), encoding="utf-8"
        )
    checkpoint_text = output_root / "selected_checkpoint_prefix.txt"
    checkpoint_text.write_text(str(selected_prefix) + "\n", encoding="utf-8")
    summary = {
        "success": True,
        "selection_split": "random_internal_validation_within_training_cameras_1_2_3",
        "external_holdout_used_for_selection": False,
        "evaluation_summary": str(evaluation_summary),
        "config": str(config),
        "selection_metric": metric,
        "evaluated_snapshot_count": len(normalized),
        "selected_iteration": selected_iteration,
        "selected_snapshot_index": selected_index,
        "selected_checkpoint_prefix": str(selected_prefix),
        "selected_metrics": best,
        "config_updated": update_config,
        "outputs": {
            "selection_csv": str(table_path),
            "selection_png": str(figure_path),
            "checkpoint_prefix_txt": str(checkpoint_text),
        },
    }
    (output_root / "selection_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary


def compare_dlc_holdout_evaluations(
    *,
    candidate_summary: Path,
    author_summary: Path,
    output_root: Path,
    maximum_candidate_to_author_ratio: float = 1.0,
    paper_reference_error_px: float = 7.44,
) -> dict[str, Any]:
    """比较候选与作者模型的同一相机4公开参考回归结果。"""

    if maximum_candidate_to_author_ratio <= 0:
        raise ValueError("maximum_candidate_to_author_ratio must be positive")
    candidate_summary = candidate_summary.resolve()
    author_summary = author_summary.resolve()
    candidate = json.loads(candidate_summary.read_text(encoding="utf-8"))
    author = json.loads(author_summary.read_text(encoding="utf-8"))
    for name, payload in (("candidate", candidate), ("author", author)):
        if payload.get("evaluation_completed") is not True:
            raise RuntimeError(f"{name} DLC holdout evaluation is incomplete")
        if payload.get("metric_scope") != "published_prediction_reference_regression_not_manual_ground_truth":
            raise RuntimeError(f"{name} DLC metric scope is not auditable")
    if candidate.get("label_h5_sha256") != author.get("label_h5_sha256"):
        raise RuntimeError("Candidate and author were evaluated on different labels")
    candidate_metrics = candidate["metrics"]
    author_metrics = author["metrics"]
    for key in ("image_count", "keypoint_count", "valid_label_count"):
        if candidate_metrics.get(key) != author_metrics.get(key):
            raise RuntimeError(f"Candidate/author evaluation population differs for {key}")
    candidate_error = float(candidate_metrics["mean_error_px"])
    author_error = float(author_metrics["mean_error_px"])
    ratio = candidate_error / author_error if author_error > 0 else float("inf")
    quality_passed = ratio <= maximum_candidate_to_author_ratio

    output_root = output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    comparison_csv = output_root / "dlc_holdout_comparison.csv"
    fields = [
        "model",
        "mean_error_px",
        "median_error_px",
        "p90_error_px",
        "pck_10px",
        "pcutoff_coverage",
    ]
    with comparison_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for name, metrics in (("candidate", candidate_metrics), ("author", author_metrics)):
            writer.writerow({"model": name, **{field: metrics[field] for field in fields[1:]}})

    figure, axes = plt.subplots(1, 3, figsize=(13, 4.5), constrained_layout=True)
    labels = ["Candidate", "Author"]
    axes[0].bar(labels, [candidate_error, author_error], color=["#4472c4", "#a5a5a5"])
    axes[0].axhline(paper_reference_error_px, color="red", linestyle="--", label="paper reference*")
    axes[0].set_ylabel("Mean error (px)")
    axes[0].set_title("External cam4 regression")
    axes[0].legend(fontsize=8)
    axes[1].bar(
        labels,
        [candidate_metrics["p90_error_px"], author_metrics["p90_error_px"]],
        color=["#4472c4", "#a5a5a5"],
    )
    axes[1].set_ylabel("P90 error (px)")
    axes[1].set_title("Tail error")
    axes[2].bar(
        labels,
        [candidate_metrics["pck_10px"], author_metrics["pck_10px"]],
        color=["#4472c4", "#a5a5a5"],
    )
    axes[2].set_ylim(0, 1)
    axes[2].set_ylabel("Fraction")
    axes[2].set_title("PCK@10px")
    figure.suptitle("*Paper 7.44px uses a different/manual protocol; shown as reference only", fontsize=9)
    comparison_png = output_root / "dlc_holdout_comparison.png"
    figure.savefig(comparison_png, dpi=180)
    plt.close(figure)

    summary = {
        "success": True,
        "quality_passed": quality_passed,
        "gate": "candidate_cam4_mean_error_not_worse_than_author_same_protocol",
        "maximum_candidate_to_author_ratio": maximum_candidate_to_author_ratio,
        "candidate_to_author_mean_error_ratio": ratio,
        "candidate_mean_error_px": candidate_error,
        "author_mean_error_px": author_error,
        "paper_reference_error_px": paper_reference_error_px,
        "paper_reference_comparable": False,
        "paper_reference_note": (
            "The released manual DLC project/test labels are unavailable; cam4 uses published "
            "prediction/reference labels, so 7.44px cannot be claimed as the same protocol."
        ),
        "candidate_summary": str(candidate_summary),
        "author_summary": str(author_summary),
        "outputs": {
            "comparison_csv": str(comparison_csv),
            "comparison_png": str(comparison_png),
        },
    }
    (output_root / "comparison_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary
