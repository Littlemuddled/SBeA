"""审计作者发布的ReID训练曲线和隐含样本规模。"""

from __future__ import annotations

import csv
import json
import math
import os
from fractions import Fraction
from pathlib import Path
from typing import Any, Mapping

import cv2
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt


REQUIRED_COLUMNS = {
    "epoch", "epoch_mins", "train_loss", "train_acc_1", "train_acc_5",
    "valid_loss", "valid_acc_1", "valid_acc_5",
}


def _read_curve(path: Path) -> list[dict[str, float]]:
    path = path.resolve()
    if not path.is_file() or path.stat().st_size == 0:
        raise RuntimeError(f"作者ReID训练CSV缺失或为空: {path}")
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    if not rows or set(rows[0]) != REQUIRED_COLUMNS:
        raise RuntimeError(f"作者ReID训练CSV列不符合发布契约: {path}")
    parsed = [{key: float(value) for key, value in row.items()} for row in rows]
    if any(not math.isfinite(value) for row in parsed for value in row.values()):
        raise RuntimeError(f"作者ReID训练CSV含NaN或无穷值: {path}")
    epochs = [int(row["epoch"]) for row in parsed]
    if epochs != list(range(len(parsed))):
        raise RuntimeError(f"作者ReID epoch不是从0开始的连续序列: {path}")
    return parsed


def _accuracy_denominator(values: list[float], maximum: int = 200_000) -> int:
    """从逐样本准确率的小数恢复能解释所有行的最小公分母。"""

    result = 1
    for value in values:
        denominator = Fraction(value).limit_denominator(maximum).denominator
        result = math.lcm(result, denominator)
        if result > maximum:
            raise RuntimeError(
                f"无法在{maximum}以内恢复作者ReID准确率样本分母: {result}"
            )
    return result


def _manifest_counts(path: Path) -> dict[str, int]:
    rows = list(csv.DictReader(path.resolve().open(encoding="utf-8")))
    if not rows or set(rows[0]) != {"path", "label", "split"}:
        raise RuntimeError(f"公开ReID manifest列无效: {path}")
    return {
        split: sum(row["split"] == split for row in rows)
        for split in ("train", "val")
    }


def audit_author_reid_training(
    *,
    experiments: Mapping[str, Path],
    public_manifests: Mapping[str, Path],
    output_dir: Path,
    expected_epochs: int = 60,
    expected_train_images: int = 72_000,
    expected_valid_images: int = 18_016,
) -> dict[str, Any]:
    if not experiments or set(public_manifests) != set(experiments):
        raise ValueError("作者曲线和公开manifest必须使用相同且非空的实验名称")
    records = []
    curves: dict[str, list[dict[str, float]]] = {}
    for name in sorted(experiments):
        curve = _read_curve(experiments[name])
        curves[name] = curve
        train_images = _accuracy_denominator([row["train_acc_1"] for row in curve])
        valid_images = _accuracy_denominator([row["valid_acc_1"] for row in curve])
        if len(curve) != expected_epochs:
            raise RuntimeError(f"作者ReID {name} epoch数变化: {len(curve)}")
        if train_images != expected_train_images or valid_images != expected_valid_images:
            raise RuntimeError(
                f"作者ReID {name}样本规模变化: train={train_images} valid={valid_images}"
            )
        best = max(curve, key=lambda row: row["valid_acc_1"])
        public = _manifest_counts(public_manifests[name])
        records.append(
            {
                "name": name,
                "epochs": len(curve),
                "author_train_images_per_epoch": train_images,
                "author_valid_images_per_epoch": valid_images,
                "best_valid_epoch": int(best["epoch"]),
                "best_valid_top1": best["valid_acc_1"],
                "best_valid_top5": best["valid_acc_5"],
                "best_valid_loss": best["valid_loss"],
                "public_temporal_train_images": public["train"],
                "public_temporal_valid_images": public["val"],
                "public_to_author_train_fraction": public["train"] / train_images,
                "public_to_author_valid_fraction": public["val"] / valid_images,
            }
        )

    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(len(curves), 2, figsize=(13, 5 * len(curves)), squeeze=False)
    for row_index, name in enumerate(sorted(curves)):
        curve = curves[name]
        epochs = [row["epoch"] for row in curve]
        accuracy_axis, loss_axis = axes[row_index]
        accuracy_axis.plot(epochs, [row["train_acc_1"] for row in curve], label="train Top-1")
        accuracy_axis.plot(epochs, [row["valid_acc_1"] for row in curve], label="valid Top-1")
        accuracy_axis.axhline(0.83256, color="tab:red", linestyle="--", label="paper 0.83256")
        accuracy_axis.set_title(f"Author ReID accuracy: {name}")
        accuracy_axis.set_ylim(0, 1)
        accuracy_axis.set_xlabel("epoch")
        accuracy_axis.set_ylabel("accuracy")
        accuracy_axis.grid(alpha=0.25)
        accuracy_axis.legend()
        loss_axis.plot(epochs, [row["train_loss"] for row in curve], label="train loss")
        loss_axis.plot(epochs, [row["valid_loss"] for row in curve], label="valid loss")
        loss_axis.set_title(f"Author ReID loss: {name}")
        loss_axis.set_xlabel("epoch")
        loss_axis.set_ylabel("cross entropy")
        loss_axis.grid(alpha=0.25)
        loss_axis.legend()
    figure.tight_layout()
    chart = output_dir / "author_reid_training_curves.png"
    figure.savefig(chart, dpi=170)
    plt.close(figure)
    image = cv2.imread(str(chart), cv2.IMREAD_COLOR)
    if image is None or image.size == 0 or float(image.std()) < 1e-3:
        raise RuntimeError(f"作者ReID训练曲线图无效: {chart}")

    report = {
        "success": True,
        "source_scope": "author released training CSV; training Python source is not released",
        "expected_epochs": expected_epochs,
        "expected_train_images_per_epoch": expected_train_images,
        "expected_valid_images_per_epoch": expected_valid_images,
        "records": records,
        "output_files": [str(chart)],
    }
    report_path = output_dir / "author_reid_training_audit.json"
    temporary = report_path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, report_path)
    return report

