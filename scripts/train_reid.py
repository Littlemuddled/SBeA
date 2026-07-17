#!/usr/bin/env python3
"""Linux EfficientNet-B4 identity training compatible with SBeA inference."""

from __future__ import annotations

import argparse
import csv
import json
import random
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from efficientnet_pytorch import EfficientNet
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--random-seed", type=int, default=1234)
    parser.add_argument("--initial-checkpoint", type=Path)
    parser.add_argument("--resume-checkpoint", type=Path)
    parser.add_argument("--freeze-backbone", action="store_true")
    return parser.parse_args()


class ManifestDataset(Dataset):
    def __init__(
        self,
        rows: list[dict[str, str]],
        class_to_index: dict[str, int],
        transform: T.Compose,
    ) -> None:
        self.rows = rows
        self.class_to_index = class_to_index
        self.transform = transform

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        row = self.rows[index]
        with Image.open(row["path"]) as image:
            rgb = image.convert("RGB")
            tensor = self.transform(rgb)
        return tensor, self.class_to_index[row["label"]]


def read_manifest(path: Path) -> tuple[list[dict[str, str]], list[str]]:
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    if not rows or set(rows[0]) != {"path", "label", "split"}:
        raise RuntimeError("Manifest columns must be exactly path,label,split")
    if any(row["split"] not in {"train", "val"} for row in rows):
        raise RuntimeError("Manifest split values must be train or val")
    missing = [row["path"] for row in rows if not Path(row["path"]).is_file()]
    if missing:
        raise RuntimeError(f"Manifest contains missing images, first: {missing[0]}")
    classes = sorted({row["label"] for row in rows})
    if len(classes) < 2:
        raise RuntimeError("ReID training requires at least two identity classes")
    for split in ("train", "val"):
        present = {row["label"] for row in rows if row["split"] == split}
        if present != set(classes):
            raise RuntimeError(f"Split {split} classes {sorted(present)} != {classes}")
    return rows, classes


def load_transfer_weights(model: nn.Module, path: Path) -> dict[str, list[str]]:
    payload = torch.load(path, map_location="cpu")
    state = payload.get("state_dict", payload.get("model_state", payload))
    if not isinstance(state, dict) or "_fc.weight" not in state:
        raise RuntimeError(f"Unsupported initial checkpoint: {path}")
    state = dict(state)
    classifier_shape = tuple(state["_fc.weight"].shape)
    current_shape = tuple(model.state_dict()["_fc.weight"].shape)
    if classifier_shape != current_shape:
        state.pop("_fc.weight", None)
        state.pop("_fc.bias", None)
    result = model.load_state_dict(state, strict=False)
    allowed_missing = {"_fc.weight", "_fc.bias"} if classifier_shape != current_shape else set()
    if set(result.missing_keys) != allowed_missing or result.unexpected_keys:
        raise RuntimeError(f"Initial checkpoint mismatch: {result}")
    return {"missing": list(result.missing_keys), "unexpected": list(result.unexpected_keys)}


def atomic_torch_save(value: object, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None,
) -> tuple[float, float]:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    correct = 0
    count = 0
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            logits = model(images)
            loss = criterion(logits, targets)
            if training:
                loss.backward()
                optimizer.step()
        total_loss += float(loss.item()) * targets.numel()
        correct += int((logits.argmax(dim=1) == targets).sum().item())
        count += targets.numel()
    if count == 0:
        raise RuntimeError("Empty DataLoader epoch")
    return total_loss / count, correct / count


def main() -> int:
    args = parse_args()
    if args.initial_checkpoint and args.resume_checkpoint:
        raise ValueError("Use either --initial-checkpoint or --resume-checkpoint, not both")
    if args.epochs < 1 or args.batch_size < 1 or args.learning_rate <= 0:
        raise ValueError("epochs, batch-size and learning-rate must be positive")
    random.seed(args.random_seed)
    np.random.seed(args.random_seed)
    torch.manual_seed(args.random_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.random_seed)
    rows, classes = read_manifest(args.manifest)
    class_to_index = {name: index for index, name in enumerate(classes)}
    normalize = T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    train_transform = T.Compose(
        [T.Resize((224, 224)), T.RandomHorizontalFlip(), T.ToTensor(), normalize]
    )
    val_transform = T.Compose([T.Resize((224, 224)), T.ToTensor(), normalize])
    train_rows = [row for row in rows if row["split"] == "train"]
    val_rows = [row for row in rows if row["split"] == "val"]
    generator = torch.Generator().manual_seed(args.random_seed)
    loaders = {
        "train": DataLoader(
            ManifestDataset(train_rows, class_to_index, train_transform),
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.workers,
            pin_memory=True,
            generator=generator,
        ),
        "val": DataLoader(
            ManifestDataset(val_rows, class_to_index, val_transform),
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.workers,
            pin_memory=True,
        ),
    }
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA device requested but torch.cuda.is_available() is false")
    model = EfficientNet.from_name("efficientnet-b4", num_classes=len(classes))
    transfer_result = None
    initial_checkpoint = str(args.initial_checkpoint) if args.initial_checkpoint else None
    if args.initial_checkpoint:
        transfer_result = load_transfer_weights(model, args.initial_checkpoint)
    if args.freeze_backbone:
        for parameter in model.parameters():
            parameter.requires_grad = False
        for parameter in model._fc.parameters():
            parameter.requires_grad = True
    model.to(device)
    optimizer = torch.optim.Adam(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    criterion = nn.CrossEntropyLoss()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    started_epoch = 0
    history: list[dict[str, float | int]] = []
    best_accuracy = -1.0
    if args.resume_checkpoint:
        resume = torch.load(args.resume_checkpoint, map_location="cpu")
        if resume.get("class_names") != classes:
            raise RuntimeError("Resume checkpoint identity classes differ from manifest")
        model.load_state_dict(resume["model_state"], strict=True)
        optimizer.load_state_dict(resume["optimizer_state"])
        started_epoch = int(resume["epoch"]) + 1
        history = list(resume.get("history", []))
        best_accuracy = float(resume.get("best_accuracy", -1.0))
        initial_checkpoint = resume.get("initial_checkpoint")
        transfer_result = resume.get("transfer_load_result")
        if bool(resume.get("freeze_backbone", False)) != args.freeze_backbone:
            raise RuntimeError("Resume checkpoint freeze_backbone setting differs from CLI")
    if started_epoch >= args.epochs:
        raise RuntimeError("Resume checkpoint already reached requested epoch count")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = time.time()
    for epoch in range(started_epoch, args.epochs):
        train_loss, train_accuracy = run_epoch(
            model, loaders["train"], criterion, device, optimizer
        )
        val_loss, val_accuracy = run_epoch(model, loaders["val"], criterion, device, None)
        record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "val_loss": val_loss,
            "val_accuracy": val_accuracy,
        }
        history.append(record)
        checkpoint = {
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "class_names": classes,
            "history": history,
            "best_accuracy": max(best_accuracy, val_accuracy),
            "initial_checkpoint": initial_checkpoint,
            "transfer_load_result": transfer_result,
            "freeze_backbone": args.freeze_backbone,
        }
        atomic_torch_save(checkpoint, args.output_dir / "last_training_checkpoint.pt")
        if val_accuracy > best_accuracy:
            best_accuracy = val_accuracy
            atomic_torch_save(model.state_dict(), args.output_dir / "best_model_state.pt")
        print(json.dumps(record), flush=True)
    atomic_torch_save(model.state_dict(), args.output_dir / "final_model_state.pt")
    with (args.output_dir / "history.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    summary = {
        "success": True,
        "manifest": str(args.manifest),
        "class_names": classes,
        "class_to_index": class_to_index,
        "train_counts": dict(Counter(row["label"] for row in train_rows)),
        "val_counts": dict(Counter(row["label"] for row in val_rows)),
        "epochs": args.epochs,
        "best_val_accuracy": best_accuracy,
        "final_metrics": history[-1],
        "freeze_backbone": args.freeze_backbone,
        "initial_checkpoint": initial_checkpoint,
        "transfer_load_result": transfer_result,
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "peak_gpu_memory_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0,
        "elapsed_seconds": time.time() - started,
        "output_files": [
            "last_training_checkpoint.pt",
            "best_model_state.pt",
            "final_model_state.pt",
            "history.csv",
        ],
    }
    (args.output_dir / "training_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
