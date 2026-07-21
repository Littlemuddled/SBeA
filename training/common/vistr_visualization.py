"""VisTR长训练的增量损失与学习率可视化。"""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402


def write_vistr_training_curve(history: Sequence[dict[str, Any]], output: Path) -> None:
    """按已完成epoch绘图并原子替换，任务中断时不会留下半张PNG。"""

    if not history:
        raise ValueError("VisTR training history is empty")
    epochs = []
    for index, record in enumerate(history):
        if int(record.get("epoch", -1)) != index:
            raise ValueError(f"VisTR history is not contiguous at {index}")
        epochs.append(index + 1)
    loss_keys = [
        key
        for key in ("loss", "loss_bbox", "loss_giou", "loss_mask", "loss_dice")
        if all(key in record for record in history)
    ]
    if "loss" not in loss_keys:
        raise ValueError("VisTR history has no total loss")
    for key in [*loss_keys, "lr"]:
        values = [float(record[key]) for record in history]
        if not all(math.isfinite(value) for value in values):
            raise ValueError(f"VisTR curve contains non-finite {key}")

    figure, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    for key in loss_keys:
        axes[0].plot(epochs, [record[key] for record in history], marker="o", label=key)
    axes[0].set(xlabel="Completed epoch", ylabel="Loss", title="VisTR training losses")
    axes[0].grid(alpha=0.25)
    axes[0].legend()
    axes[1].plot(epochs, [record["lr"] for record in history], marker="o", color="#e15759")
    axes[1].set(xlabel="Completed epoch", ylabel="Learning rate", title="Optimizer schedule")
    axes[1].set_yscale("log")
    axes[1].grid(alpha=0.25)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.stem + ".tmp" + output.suffix)
    figure.savefig(temporary, dpi=180)
    plt.close(figure)
    os.replace(temporary, output)

