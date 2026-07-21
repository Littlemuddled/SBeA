"""审计ReID教师logits缓存与训练标签是否逐样本对齐。

蒸馏训练会先按 ``shuffle=False`` 缓存教师输出，随后训练DataLoader通过样本索引
取回对应logits。本模块不重新执行神经网络，只读取缓存并验证数据指纹、类别顺序、
样本行号和标签一致性，因此可在GPU满负载训练期间低成本运行。
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Mapping

import cv2
import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(4 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def _is_below(path: Path, root: Path) -> bool:
    """按路径组件判断归属，避免字符串前缀把 ``train2`` 误认为 ``train``。"""

    try:
        path.resolve().relative_to(root.resolve())
    except ValueError:
        return False
    return True


def _confusion_metrics(
    targets: np.ndarray,
    predictions: np.ndarray,
    classes: list[str],
) -> tuple[np.ndarray, dict[str, Any]]:
    confusion = np.zeros((len(classes), len(classes)), dtype=np.int64)
    np.add.at(confusion, (targets, predictions), 1)
    per_class = {}
    for index, name in enumerate(classes):
        count = int(confusion[index].sum())
        per_class[name] = {
            "correct": int(confusion[index, index]),
            "count": count,
            "accuracy": float(confusion[index, index] / max(count, 1)),
        }
    return confusion, {
        "sample_count": int(targets.size),
        "top1_accuracy": float(np.mean(targets == predictions)),
        "macro_top1_accuracy": float(
            np.mean([record["accuracy"] for record in per_class.values()])
        ),
        "mismatch_count": int(np.sum(targets != predictions)),
        "per_class": per_class,
        "confusion_matrix": confusion.tolist(),
    }


def _write_dashboard(
    *,
    metrics: Mapping[str, dict[str, Any]],
    confusions: Mapping[str, np.ndarray],
    mean_confidences: Mapping[str, float],
    classes: list[str],
    output: Path,
) -> None:
    names = list(metrics)
    figure, axes = plt.subplots(
        2,
        max(len(names), 2),
        figsize=(6 * max(len(names), 2), 11),
        constrained_layout=True,
        squeeze=False,
    )
    accuracy_axis = axes[0, 0]
    x = np.arange(len(names))
    accuracy_axis.bar(
        x - 0.18,
        [metrics[name]["top1_accuracy"] for name in names],
        width=0.36,
        label="Top-1",
    )
    accuracy_axis.bar(
        x + 0.18,
        [mean_confidences[name] for name in names],
        width=0.36,
        label="Mean confidence",
    )
    accuracy_axis.set(
        title="Teacher alignment by source",
        ylabel="fraction",
        ylim=(0, 1),
        xticks=x,
        xticklabels=names,
    )
    accuracy_axis.tick_params(axis="x", rotation=20)
    accuracy_axis.grid(axis="y", alpha=0.25)
    accuracy_axis.legend()

    mismatch_axis = axes[0, 1]
    mismatch_axis.bar(
        names,
        [metrics[name]["mismatch_count"] for name in names],
        color="tab:red",
    )
    mismatch_axis.set(title="Teacher/label conflicts", ylabel="samples")
    mismatch_axis.tick_params(axis="x", rotation=20)
    mismatch_axis.grid(axis="y", alpha=0.25)
    for column in range(2, axes.shape[1]):
        axes[0, column].axis("off")

    for column, name in enumerate(names):
        matrix = confusions[name].astype(np.float64)
        normalized = matrix / np.maximum(matrix.sum(axis=1, keepdims=True), 1)
        axis = axes[1, column]
        image = axis.imshow(normalized, cmap="Blues", vmin=0, vmax=1)
        axis.set(
            title=f"{name} confusion",
            xlabel="Teacher prediction",
            ylabel="Training label",
            xticks=range(len(classes)),
            yticks=range(len(classes)),
            xticklabels=classes,
            yticklabels=classes,
        )
        axis.tick_params(axis="x", rotation=45)
        figure.colorbar(image, ax=axis, fraction=0.046)
    for column in range(len(names), axes.shape[1]):
        axes[1, column].axis("off")

    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=170)
    plt.close(figure)
    image = cv2.imread(str(output), cv2.IMREAD_COLOR)
    if image is None or image.size == 0 or float(image.std()) < 1e-3:
        raise RuntimeError(f"ReID教师对齐审计图无效: {output}")


def analyze_reid_teacher_alignment(
    *,
    manifest: Path,
    cache: Path,
    output_dir: Path,
    group_roots: Mapping[str, Path],
    require_all_grouped: bool = True,
) -> dict[str, Any]:
    """验证缓存契约并分别统计每类训练来源的教师标签一致率。"""

    manifest = manifest.resolve()
    cache = cache.resolve()
    if not manifest.is_file() or not cache.is_file():
        raise FileNotFoundError(manifest if not manifest.is_file() else cache)
    if not group_roots or any(not name.strip() for name in group_roots):
        raise ValueError("ReID教师对齐审计至少需要一个非空数据分组")
    roots = {name: root.resolve() for name, root in group_roots.items()}
    if any(not root.is_dir() for root in roots.values()):
        missing = [str(root) for root in roots.values() if not root.is_dir()]
        raise FileNotFoundError(f"ReID教师对齐分组目录不存在: {missing}")

    rows = list(csv.DictReader(manifest.open(encoding="utf-8")))
    if not rows or set(rows[0]) != {"path", "label", "split"}:
        raise RuntimeError("ReID教师对齐manifest列必须为path,label,split")
    train_rows = [row for row in rows if row["split"] == "train"]
    classes = sorted({row["label"] for row in rows})
    class_to_index = {name: index for index, name in enumerate(classes)}
    if not train_rows or any(row["label"] not in class_to_index for row in train_rows):
        raise RuntimeError("ReID教师对齐训练集为空或含未知身份")

    payload = torch.load(cache, map_location="cpu")
    if not isinstance(payload, dict) or not isinstance(payload.get("logits"), torch.Tensor):
        raise RuntimeError("ReID教师缓存必须包含logits张量")
    contract = payload.get("contract")
    if not isinstance(contract, dict):
        raise RuntimeError("ReID教师缓存缺少契约")
    manifest_sha = _sha256(manifest)
    if contract.get("manifest_fingerprint", {}).get("sha256") != manifest_sha:
        raise RuntimeError("ReID教师缓存manifest指纹与当前文件不一致")
    if contract.get("class_names") != classes:
        raise RuntimeError("ReID教师缓存类别顺序与当前manifest不一致")

    logits = payload["logits"].float().contiguous()
    if tuple(logits.shape) != (len(train_rows), len(classes)):
        raise RuntimeError(
            f"ReID教师logits形状{tuple(logits.shape)} != "
            f"{(len(train_rows), len(classes))}"
        )
    if not torch.isfinite(logits).all():
        raise RuntimeError("ReID教师logits含NaN或Inf")
    probabilities = torch.softmax(logits, dim=1).numpy()
    predictions = probabilities.argmax(axis=1)
    confidences = probabilities[np.arange(len(train_rows)), predictions]
    targets = np.asarray(
        [class_to_index[row["label"]] for row in train_rows], dtype=np.int64
    )

    assignments: list[str] = []
    for row in train_rows:
        path = Path(row["path"])
        matches = [name for name, root in roots.items() if _is_below(path, root)]
        if len(matches) > 1:
            raise RuntimeError(f"ReID训练图片同时命中多个来源分组: {path}")
        assignments.append(matches[0] if matches else "unmatched")
    unmatched_count = assignments.count("unmatched")
    if require_all_grouped and unmatched_count:
        first = train_rows[assignments.index("unmatched")]["path"]
        raise RuntimeError(
            f"ReID训练图片有{unmatched_count}张未归组，首个路径: {first}"
        )

    metric_names = ["overall", *roots]
    if unmatched_count:
        metric_names.append("unmatched")
    metrics: dict[str, dict[str, Any]] = {}
    confusions: dict[str, np.ndarray] = {}
    mean_confidences: dict[str, float] = {}
    for name in metric_names:
        mask = (
            np.ones(len(train_rows), dtype=bool)
            if name == "overall"
            else np.asarray([assignment == name for assignment in assignments])
        )
        if not np.any(mask):
            raise RuntimeError(f"ReID教师对齐分组没有样本: {name}")
        confusion, group_metrics = _confusion_metrics(
            targets[mask], predictions[mask], classes
        )
        group_metrics["mean_confidence"] = float(np.mean(confidences[mask]))
        metrics[name] = group_metrics
        confusions[name] = confusion
        mean_confidences[name] = group_metrics["mean_confidence"]

    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = output_dir / "teacher_alignment_predictions.csv"
    with predictions_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "path", "group", "label", "teacher_prediction", "confidence", "match"
            ],
        )
        writer.writeheader()
        for row, group, prediction, confidence, target in zip(
            train_rows, assignments, predictions, confidences, targets
        ):
            writer.writerow(
                {
                    "path": row["path"],
                    "group": group,
                    "label": row["label"],
                    "teacher_prediction": classes[int(prediction)],
                    "confidence": float(confidence),
                    "match": bool(prediction == target),
                }
            )
    dashboard = output_dir / "teacher_alignment_dashboard.png"
    _write_dashboard(
        metrics=metrics,
        confusions=confusions,
        mean_confidences=mean_confidences,
        classes=classes,
        output=dashboard,
    )
    report = {
        "success": True,
        "manifest": str(manifest),
        "manifest_sha256": manifest_sha,
        "cache": str(cache),
        "cache_contract": contract,
        "class_names": classes,
        "train_row_count": len(train_rows),
        "group_roots": {name: str(root) for name, root in roots.items()},
        "unmatched_count": unmatched_count,
        "metrics": metrics,
        "output_files": [str(predictions_path), str(dashboard)],
    }
    report_path = output_dir / "teacher_alignment_summary.json"
    temporary = report_path.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    os.replace(temporary, report_path)
    return report
