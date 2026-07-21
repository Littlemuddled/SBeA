"""根据DLC内部验证快照曲线判断是否已有提前停止证据。"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402


def analyze_dlc_early_stopping(
    *,
    evaluation_summary: Path,
    output_root: Path,
    metric: str = "Test error(px)",
    tail_snapshot_count: int = 3,
    material_improvement_px: float = 0.1,
    required_post_lr_iteration: int = 750_000,
) -> dict[str, Any]:
    """只用训练相机内部valid曲线执行预注册提前停止规则。

    ``required_post_lr_iteration``保证至少观察一次730k学习率下降后的快照；在此之前
    即使训练loss平稳也只报告证据不足，不建议停止。
    """

    if tail_snapshot_count < 3 or material_improvement_px <= 0:
        raise ValueError("DLC提前停止尾窗至少3个快照，实质改善阈值必须为正")
    evaluation_summary = evaluation_summary.resolve()
    payload = json.loads(evaluation_summary.read_text(encoding="utf-8"))
    if payload.get("success") is not True:
        raise RuntimeError("DLC提前停止输入评价未声明成功")
    if payload.get("evaluation_method") != "deeplabcut.evaluate_network":
        raise RuntimeError("DLC提前停止必须读取官方evaluate_network结果")
    rows = payload.get("all_metrics")
    if not isinstance(rows, list) or len(rows) < tail_snapshot_count:
        raise RuntimeError("DLC提前停止评价快照数量不足")
    normalized = []
    for row in rows:
        iteration = int(float(row.get("Training iterations:", -1)))
        value = float(row.get(metric, math.nan))
        if iteration <= 0 or not math.isfinite(value):
            raise RuntimeError(f"DLC提前停止曲线含无效值: {row}")
        normalized.append({"iteration": iteration, "value": value})
    normalized.sort(key=lambda row: row["iteration"])
    if len({row["iteration"] for row in normalized}) != len(normalized):
        raise RuntimeError("DLC提前停止曲线含重复快照")

    tail = normalized[-tail_snapshot_count:]
    best = min(normalized, key=lambda row: (row["value"], row["iteration"]))
    latest = normalized[-1]
    tail_range = max(row["value"] for row in tail) - min(
        row["value"] for row in tail
    )
    tail_first_to_best_improvement = tail[0]["value"] - min(
        row["value"] for row in tail
    )
    post_lr_evidence_available = latest["iteration"] >= required_post_lr_iteration
    latest_is_best = latest["iteration"] == best["iteration"]
    plateau_detected = (
        tail_range < material_improvement_px
        and tail_first_to_best_improvement < material_improvement_px
    )
    stop_recommended = (
        post_lr_evidence_available and plateau_detected and not latest_is_best
    )
    decision = (
        "stop_after_current_complete_snapshot"
        if stop_recommended
        else (
            "continue_until_post_lr_evidence"
            if not post_lr_evidence_available
            else "continue_training"
        )
    )

    output_root = output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(10, 5), constrained_layout=True)
    iterations = [row["iteration"] for row in normalized]
    values = [row["value"] for row in normalized]
    axis.plot(iterations, values, marker="o", label=metric)
    axis.scatter([best["iteration"]], [best["value"]], color="tab:green", s=80,
                 label="best internal valid")
    axis.axvline(required_post_lr_iteration, color="tab:orange", linestyle="--",
                 label="first required post-LR snapshot")
    axis.set(
        title=f"DLC early-stop evidence | decision={decision}",
        xlabel="training iteration",
        ylabel=metric,
    )
    axis.grid(alpha=0.25)
    axis.legend()
    chart = output_root / "dlc_early_stopping_diagnostic.png"
    figure.savefig(chart, dpi=180)
    plt.close(figure)
    image = cv2.imread(str(chart), cv2.IMREAD_COLOR)
    if image is None or image.size == 0 or float(image.std()) < 1e-3:
        raise RuntimeError(f"DLC提前停止诊断图无效: {chart}")

    report = {
        "success": True,
        "decision_scope": "train_camera_internal_validation_only",
        "external_camera4_used": False,
        "evaluation_summary": str(evaluation_summary),
        "metric": metric,
        "evaluated_snapshot_count": len(normalized),
        "snapshots": normalized,
        "tail_snapshot_count": tail_snapshot_count,
        "tail_snapshots": tail,
        "material_improvement_px": material_improvement_px,
        "tail_range_px": tail_range,
        "tail_first_to_best_improvement_px": tail_first_to_best_improvement,
        "required_post_lr_iteration": required_post_lr_iteration,
        "post_lr_evidence_available": post_lr_evidence_available,
        "best": best,
        "latest": latest,
        "latest_is_best": latest_is_best,
        "plateau_detected": plateau_detected,
        "stop_recommended": stop_recommended,
        "decision": decision,
        "output_files": [str(chart)],
    }
    report_path = output_root / "early_stopping_summary.json"
    temporary = report_path.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    os.replace(temporary, report_path)
    return report
