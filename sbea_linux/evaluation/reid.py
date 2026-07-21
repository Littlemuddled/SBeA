"""EfficientNet-B4 身份模型的跨会话验证、混淆矩阵和错误样本可视化。"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import cv2
import matplotlib
import numpy as np
import torch
from efficientnet_pytorch import EfficientNet
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402


class EvaluationDataset(Dataset):
    def __init__(self, rows: list[dict[str, str]], classes: list[str]) -> None:
        self.rows = rows
        self.class_to_index = {name: index for index, name in enumerate(classes)}
        self.transform = T.Compose(
            [
                T.Resize((224, 224)),
                T.ToTensor(),
                T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ]
        )

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int, int]:
        row = self.rows[index]
        with Image.open(row["path"]) as image:
            tensor = self.transform(image.convert("RGB"))
        return tensor, self.class_to_index[row["label"]], index


def _load_state(path: Path) -> dict[str, torch.Tensor]:
    state = torch.load(path, map_location="cpu")
    if "model_state" in state:
        state = state["model_state"]
    elif "state_dict" in state:
        state = state["state_dict"]
    if not isinstance(state, dict) or "_fc.weight" not in state:
        raise RuntimeError(f"Unsupported ReID checkpoint: {path}")
    return state


def _confusion_figure(matrix: np.ndarray, classes: list[str], output: Path) -> None:
    normalized = matrix / np.maximum(matrix.sum(axis=1, keepdims=True), 1)
    figure, axis = plt.subplots(figsize=(10, 9), constrained_layout=True)
    image = axis.imshow(normalized, cmap="Blues", vmin=0, vmax=1)
    axis.set_xticks(range(len(classes)), classes, rotation=45, ha="right")
    axis.set_yticks(range(len(classes)), classes)
    # 服务器通常没有中文字体；图中文字使用英文，源码说明仍保留中文。
    axis.set_xlabel("Predicted identity")
    axis.set_ylabel("Ground-truth identity")
    axis.set_title("ReID confusion matrix (row normalized)")
    for row in range(len(classes)):
        for column in range(len(classes)):
            axis.text(
                column,
                row,
                f"{normalized[row, column]:.2f}\n({matrix[row, column]})",
                ha="center",
                va="center",
                fontsize=7,
                color="white" if normalized[row, column] > 0.55 else "black",
            )
    figure.colorbar(image, ax=axis, fraction=0.046)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=170)
    plt.close(figure)


def _error_montage(records: list[dict[str, Any]], output: Path) -> None:
    errors = [record for record in records if record["true_id"] != record["predicted_id"]]
    selected = errors[:20] if errors else records[:20]
    tiles = []
    for record in selected:
        image = cv2.imread(record["path"], cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError(f"Cannot decode ReID evaluation image: {record['path']}")
        cv2.rectangle(image, (0, 0), (image.shape[1], 32), (0, 0, 0), -1)
        cv2.putText(
            image,
            f"GT {record['true_id']} -> {record['predicted_id']} {record['confidence']:.2f}",
            (5, 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        tiles.append(image)
    columns = 5
    blank = np.zeros_like(tiles[0])
    rows = []
    for start in range(0, len(tiles), columns):
        row = tiles[start : start + columns]
        row += [blank] * (columns - len(row))
        rows.append(np.concatenate(row, axis=1))
    output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output), np.concatenate(rows, axis=0)):
        raise RuntimeError(f"Cannot write ReID error montage: {output}")


def _per_class_accuracy(
    confusion: np.ndarray,
    classes: list[str],
) -> tuple[dict[str, dict[str, float | int]], float]:
    """同时返回逐类和宏平均准确率，避免类别不均衡时误用总体Top-1。"""

    if confusion.shape != (len(classes), len(classes)):
        raise ValueError("ReID confusion matrix shape differs from class count")
    per_class = {
        name: {
            "correct": int(confusion[index, index]),
            "count": int(confusion[index].sum()),
            "accuracy": float(
                confusion[index, index] / max(confusion[index].sum(), 1)
            ),
        }
        for index, name in enumerate(classes)
    }
    macro_top1 = float(np.mean([per_class[name]["accuracy"] for name in classes]))
    return per_class, macro_top1


def evaluate_reid(
    *,
    checkpoint: Path,
    manifest: Path,
    output_root: Path,
    device_name: str,
    batch_size: int,
    workers: int,
    split: str = "val",
    split_policy: str = "20 cm published session validates 50 cm training session",
) -> dict[str, Any]:
    if not split_policy.strip():
        raise ValueError("ReID split_policy must be non-empty")
    if split not in {"val", "test"}:
        raise ValueError("ReID evaluation split must be val or test")
    all_rows = list(csv.DictReader(manifest.open(encoding="utf-8")))
    if not all_rows or set(all_rows[0]) != {"path", "label", "split"}:
        raise RuntimeError("ReID evaluation manifest columns must be path,label,split")
    rows = [row for row in all_rows if row["split"] == split]
    classes = sorted({row["label"] for row in rows})
    if len(classes) < 2 or not rows:
        raise RuntimeError(
            f"ReID {split} manifest is empty or has fewer than two identities"
        )
    state = _load_state(checkpoint)
    if int(state["_fc.weight"].shape[0]) != len(classes):
        raise RuntimeError("ReID checkpoint class count differs from manifest")
    model = EfficientNet.from_name("efficientnet-b4", num_classes=len(classes))
    load_result = model.load_state_dict(state, strict=True)
    device = torch.device(device_name)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("Full ReID validation requires CUDA")
    model.to(device).eval()
    loader = DataLoader(
        EvaluationDataset(rows, classes),
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=True,
    )
    probabilities = np.empty((len(rows), len(classes)), dtype=np.float32)
    targets = np.empty(len(rows), dtype=np.int64)
    torch.cuda.reset_peak_memory_stats(device)
    with torch.no_grad():
        for images, batch_targets, indices in loader:
            values = model(images.to(device, non_blocking=True)).softmax(dim=1).cpu().numpy()
            index_array = indices.numpy()
            probabilities[index_array] = values
            targets[index_array] = batch_targets.numpy()
    if not np.isfinite(probabilities).all():
        raise RuntimeError("ReID validation contains non-finite probabilities")
    predicted = probabilities.argmax(axis=1)
    confusion = np.zeros((len(classes), len(classes)), dtype=np.int64)
    np.add.at(confusion, (targets, predicted), 1)
    records = []
    for row, target, prediction, values in zip(rows, targets, predicted, probabilities):
        records.append(
            {
                "path": row["path"],
                "true_id": classes[int(target)],
                "predicted_id": classes[int(prediction)],
                "confidence": float(values[prediction]),
                "correct": bool(target == prediction),
            }
        )
    output_root.mkdir(parents=True, exist_ok=True)
    predictions_path = output_root / (
        "validation_predictions.csv" if split == "val" else "test_predictions.csv"
    )
    with predictions_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    confusion_path = output_root / "reid_confusion_matrix.png"
    errors_path = output_root / "reid_errors_or_samples.jpg"
    _confusion_figure(confusion, classes, confusion_path)
    _error_montage(records, errors_path)
    per_class, macro_top1_accuracy = _per_class_accuracy(confusion, classes)
    top3 = np.argsort(probabilities, axis=1)[:, -3:]
    summary = {
        "success": True,
        "checkpoint": str(checkpoint),
        "manifest": str(manifest),
        "split": split,
        "split_policy": split_policy,
        "load_result": str(load_result),
        "class_names": classes,
        "image_count": len(rows),
        "top1_accuracy": float(np.mean(predicted == targets)),
        "macro_top1_accuracy": macro_top1_accuracy,
        "top3_accuracy": float(np.mean([target in choices for target, choices in zip(targets, top3)])),
        "mean_confidence": float(np.mean(probabilities[np.arange(len(rows)), predicted])),
        "per_class": per_class,
        "confusion_matrix": confusion.tolist(),
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device),
        "peak_gpu_memory_bytes": torch.cuda.max_memory_allocated(device),
        "output_files": [predictions_path.name, confusion_path.name, errors_path.name],
    }
    (output_root / "evaluation_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary
