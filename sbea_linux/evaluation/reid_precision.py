"""比较ReID在训练加速精度与正式推理精度下的预测差异。"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import torch
from efficientnet_pytorch import EfficientNet
from torch.utils.data import DataLoader

from sbea_linux.evaluation.reid import EvaluationDataset, _load_state

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402


MODES = (
    ("fp32_contiguous", False, False),
    ("fp32_channels_last", False, True),
    ("amp_contiguous", True, False),
    ("amp_channels_last", True, True),
)


def _prediction_sha256(values: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(values).tobytes()).hexdigest()


def probe_reid_inference_modes(
    *,
    checkpoint: Path,
    manifest: Path,
    output_dir: Path,
    device_name: str,
    batch_size: int,
    workers: int,
) -> dict[str, Any]:
    """在同一数据顺序上比较四种数值/内存格式，定位选模指标漂移。"""

    if batch_size < 1 or workers < 0:
        raise ValueError("batch_size must be positive and workers non-negative")
    rows = list(csv.DictReader(manifest.open(encoding="utf-8")))
    rows = [row for row in rows if row["split"] == "val"]
    classes = sorted({row["label"] for row in rows})
    if not rows or len(classes) < 2:
        raise RuntimeError("ReID precision probe requires a non-empty multi-class val split")
    state = _load_state(checkpoint)
    if int(state["_fc.weight"].shape[0]) != len(classes):
        raise RuntimeError("ReID precision probe class count differs from checkpoint")
    device = torch.device(device_name)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("ReID precision probe requires CUDA")
    loader = DataLoader(
        EvaluationDataset(rows, classes),
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=True,
        persistent_workers=workers > 0,
    )
    targets = np.asarray([classes.index(row["label"]) for row in rows], dtype=np.int64)
    predictions: dict[str, np.ndarray] = {}
    metrics: dict[str, dict[str, Any]] = {}
    for name, use_amp, channels_last in MODES:
        # 每种模式重新构造模型，防止转换参数内存格式后污染下一组对照。
        model = EfficientNet.from_name("efficientnet-b4", num_classes=len(classes))
        model.load_state_dict(state, strict=True)
        model.to(device).eval()
        if channels_last:
            model.to(memory_format=torch.channels_last)
        values = np.empty(len(rows), dtype=np.int64)
        torch.cuda.reset_peak_memory_stats(device)
        with torch.no_grad():
            for images, _, indices in loader:
                images = images.to(
                    device=device,
                    non_blocking=True,
                    memory_format=(
                        torch.channels_last
                        if channels_last
                        else torch.contiguous_format
                    ),
                )
                with torch.cuda.amp.autocast(enabled=use_amp):
                    logits = model(images)
                values[indices.numpy()] = logits.argmax(dim=1).cpu().numpy()
        predictions[name] = values
        metrics[name] = {
            "accuracy": float(np.mean(values == targets)),
            "correct_count": int(np.count_nonzero(values == targets)),
            "prediction_sha256": _prediction_sha256(values),
            "peak_gpu_memory_bytes": int(torch.cuda.max_memory_allocated(device)),
            "amp": use_amp,
            "channels_last": channels_last,
        }
        del model
        torch.cuda.empty_cache()

    names = [item[0] for item in MODES]
    disagreement = np.zeros((len(names), len(names)), dtype=np.int64)
    for row, left in enumerate(names):
        for column, right in enumerate(names):
            disagreement[row, column] = int(
                np.count_nonzero(predictions[left] != predictions[right])
            )
    output_dir.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(1, 2, figsize=(14, 5), constrained_layout=True)
    axes[0].bar(names, [metrics[name]["accuracy"] for name in names], color="#2f7d65")
    axes[0].set_ylim(0, 1)
    axes[0].set_ylabel("Top-1 accuracy")
    axes[0].set_title("ReID inference precision comparison")
    axes[0].tick_params(axis="x", rotation=20)
    image = axes[1].imshow(disagreement, cmap="Reds")
    axes[1].set_xticks(range(len(names)), names, rotation=25, ha="right")
    axes[1].set_yticks(range(len(names)), names)
    axes[1].set_title("Prediction disagreement count")
    for row in range(len(names)):
        for column in range(len(names)):
            axes[1].text(column, row, str(disagreement[row, column]), ha="center", va="center")
    figure.colorbar(image, ax=axes[1], fraction=0.046)
    plot_path = output_dir / "reid_precision_modes.png"
    figure.savefig(plot_path, dpi=170)
    plt.close(figure)
    summary = {
        "success": True,
        "checkpoint": str(checkpoint.resolve()),
        "manifest": str(manifest.resolve()),
        "image_count": len(rows),
        "class_names": classes,
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device),
        "torch_backend": {
            "matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
            "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
            "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        },
        "modes": metrics,
        "disagreement_counts": disagreement.tolist(),
        "output_files": [str(plot_path)],
    }
    summary_path = output_dir / "reid_precision_modes.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
