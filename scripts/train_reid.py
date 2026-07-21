#!/usr/bin/env python3
"""Linux EfficientNet-B4 identity training compatible with SBeA inference."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import matplotlib
from efficientnet_pytorch import EfficientNet
from efficientnet_pytorch.utils import load_pretrained_weights
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

from sbea_linux.training.reid_distillation import (
    reid_distillation_loss,
    reid_feature_alignment_loss,
)

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402


# 训练可以使用AMP和channels-last提速；checkpoint选择必须与最终部署使用的
# FP32 contiguous推理一致，避免半精度边界样本造成valid指标虚高。
SELECTION_INFERENCE_CONTRACT = "fp32_contiguous_deployment_v1"


def plot_training_history(
    history: list[dict[str, float | int]], output: Path
) -> None:
    """把完整训练曲线写成人可直接检查的图片，并在落盘后重新解码。"""

    if not history:
        raise RuntimeError("Cannot plot an empty ReID training history")
    epochs = [int(row["epoch"]) + 1 for row in history]
    figure, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    axes[0].plot(epochs, [float(row["train_loss"]) for row in history], label="train")
    axes[0].plot(epochs, [float(row["val_loss"]) for row in history], label="valid")
    axes[0].set(title="ReID loss", xlabel="epoch", ylabel="cross entropy")
    axes[0].legend()
    axes[0].grid(alpha=0.25)
    axes[1].plot(
        epochs, [float(row["train_accuracy"]) for row in history], label="train"
    )
    axes[1].plot(
        epochs, [float(row["val_accuracy"]) for row in history], label="valid"
    )
    axes[1].set(title="ReID accuracy", xlabel="epoch", ylabel="Top-1", ylim=(0, 1))
    axes[1].legend()
    axes[1].grid(alpha=0.25)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=170)
    plt.close(figure)
    with Image.open(output) as image:
        image.verify()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument(
        "--backbone-learning-rate",
        type=float,
        help="骨干学习率；设置后EfficientNet骨干和身份头使用不同学习率",
    )
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--label-smoothing", type=float, default=0.0)
    parser.add_argument(
        "--no-horizontal-flip",
        action="store_true",
        help="关闭四视角拼接图水平翻转，保持相机排列和官方输入方向",
    )
    parser.add_argument(
        "--augmentation-profile",
        choices=("legacy", "official_pyd_structure"),
        default="legacy",
        help=(
            "legacy保持旧Resize/可选水平翻转；official_pyd_structure复现"
            "官方train_id.pyd已取证的旋转、双向翻转和padding crop顺序"
        ),
    )
    parser.add_argument("--random-rotation-degrees", type=float)
    parser.add_argument("--horizontal-flip-probability", type=float)
    parser.add_argument("--vertical-flip-probability", type=float)
    parser.add_argument("--random-crop-padding", type=int)
    parser.add_argument(
        "--epoch-repeat-factor",
        type=int,
        default=1,
        help="每轮重复采样基础train集合的次数；用于显式模拟更大的每轮样本暴露量",
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--amp",
        action="store_true",
        help="在CUDA上使用FP16自动混合精度和GradScaler",
    )
    parser.add_argument(
        "--channels-last",
        action="store_true",
        help="使用NHWC内存布局以提高Tensor Core卷积吞吐",
    )
    parser.add_argument(
        "--allow-tf32",
        action="store_true",
        help="允许Ampere及更新GPU使用TF32矩阵乘和卷积",
    )
    parser.add_argument(
        "--cudnn-benchmark",
        action="store_true",
        help="为固定224x224输入启用cuDNN卷积算法自动选择",
    )
    parser.add_argument("--prefetch-factor", type=int, default=2)
    parser.add_argument(
        "--checkpoint-every",
        type=int,
        default=1,
        help="每隔多少轮保存含优化器的last断点；最终轮始终保存",
    )
    parser.add_argument(
        "--teacher-checkpoint",
        type=Path,
        help="可选冻结教师；学生仍由下面四种初始化来源之一开始",
    )
    parser.add_argument("--distillation-alpha", type=float, default=0.0)
    parser.add_argument("--distillation-temperature", type=float, default=1.0)
    parser.add_argument(
        "--feature-distillation-weight",
        type=float,
        default=0.0,
        help="教师/学生全局池化特征余弦损失权重；0保持旧logit-only行为",
    )
    parser.add_argument("--random-seed", type=int, default=1234)
    parser.add_argument("--initial-checkpoint", type=Path)
    parser.add_argument("--resume-checkpoint", type=Path)
    parser.add_argument(
        "--imagenet-checkpoint",
        type=Path,
        help="EfficientNet-B4官方ImageNet权重；只加载骨干，10类身份头随机初始化",
    )
    parser.add_argument(
        "--random-initialization",
        action="store_true",
        help="显式确认 EfficientNet-B4 全参数从随机初始化开始",
    )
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

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int, int]:
        row = self.rows[index]
        with Image.open(row["path"]) as image:
            rgb = image.convert("RGB")
            tensor = self.transform(rgb)
        return tensor, self.class_to_index[row["label"]], index


class RepeatedDataset(Dataset):
    """重复基础训练集，同时让每次读取独立执行随机数据增强。"""

    def __init__(self, dataset: Dataset, repeat_factor: int) -> None:
        if len(dataset) < 1 or repeat_factor < 1:
            raise ValueError("RepeatedDataset requires non-empty data and positive factor")
        self.dataset = dataset
        self.repeat_factor = repeat_factor

    def __len__(self) -> int:
        return len(self.dataset) * self.repeat_factor

    def __getitem__(self, index: int):
        return self.dataset[index % len(self.dataset)]


def build_reid_transforms(args: argparse.Namespace) -> tuple[T.Compose, T.Compose]:
    """构建训练/验证变换，并严格区分已知结构与未知官方参数。

    官方Windows扩展已能取证变换顺序，但发布包缺少``config_reid.yaml``，
    因此结构化增强模式要求调用方显式给出全部数值，避免把猜测冒充官方值。
    """

    normalize = T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    if args.augmentation_profile == "legacy":
        train_transforms: list[object] = [T.Resize((224, 224))]
        if not args.no_horizontal_flip:
            train_transforms.append(T.RandomHorizontalFlip())
        train_transforms.extend([T.ToTensor(), normalize])
        return (
            T.Compose(train_transforms),
            T.Compose([T.Resize((224, 224)), T.ToTensor(), normalize]),
        )

    if args.no_horizontal_flip:
        raise ValueError(
            "official_pyd_structure uses its explicit horizontal flip probability; "
            "do not combine it with --no-horizontal-flip"
        )
    required = {
        "random_rotation_degrees": args.random_rotation_degrees,
        "horizontal_flip_probability": args.horizontal_flip_probability,
        "vertical_flip_probability": args.vertical_flip_probability,
        "random_crop_padding": args.random_crop_padding,
    }
    missing = [name for name, value in required.items() if value is None]
    if missing:
        raise ValueError(
            "official_pyd_structure requires explicit values for: " + ", ".join(missing)
        )
    if args.random_rotation_degrees < 0:
        raise ValueError("random-rotation-degrees must be non-negative")
    if not 0 <= args.horizontal_flip_probability <= 1:
        raise ValueError("horizontal-flip-probability must be in [0,1]")
    if not 0 <= args.vertical_flip_probability <= 1:
        raise ValueError("vertical-flip-probability must be in [0,1]")
    if args.random_crop_padding < 0:
        raise ValueError("random-crop-padding must be non-negative")
    train_transform = T.Compose(
        [
            T.Resize(224),
            T.RandomRotation(args.random_rotation_degrees),
            T.RandomHorizontalFlip(p=args.horizontal_flip_probability),
            T.RandomVerticalFlip(p=args.vertical_flip_probability),
            T.RandomCrop((224, 224), padding=args.random_crop_padding),
            T.ToTensor(),
            normalize,
        ]
    )
    # 官方pyd对已经落盘为224×224的valid图只执行ToTensor和Normalize。
    val_transform = T.Compose([T.ToTensor(), normalize])
    return train_transform, val_transform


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


def file_sha256(path: Path) -> str:
    """流式计算训练manifest指纹，防止同路径内容变化后错误续跑。"""

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(4 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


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


def _forward_with_pooled_features(
    model: nn.Module,
    images: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """复现EfficientNet forward并同时返回dropout之前的全局池化特征。"""

    if not all(
        hasattr(model, name)
        for name in ("extract_features", "_avg_pooling", "_dropout", "_fc")
    ):
        raise TypeError("Feature distillation requires an EfficientNet-compatible model")
    feature_maps = model.extract_features(images)
    pooled = model._avg_pooling(feature_maps).flatten(start_dim=1)
    logits = model._fc(model._dropout(pooled))
    return logits, pooled


def teacher_logits_cache(
    *,
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool,
    channels_last: bool,
    cache_path: Path,
    contract: dict[str, object],
    class_count: int,
    cache_features: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """一次计算固定train图的教师logits，并用数据/权重指纹防止陈旧复用。"""

    if cache_path.is_file():
        saved = torch.load(cache_path, map_location="cpu")
        logits = saved.get("logits") if isinstance(saved, dict) else None
        features = saved.get("features") if isinstance(saved, dict) else None
        features_valid = (
            isinstance(features, torch.Tensor)
            and tuple(features.shape) == (len(loader.dataset), 1792)
            and torch.isfinite(features).all()
        )
        if (
            isinstance(saved, dict)
            and saved.get("contract") == contract
            and isinstance(logits, torch.Tensor)
            and tuple(logits.shape) == (len(loader.dataset), class_count)
            and torch.isfinite(logits).all()
            and (features_valid if cache_features else features is None)
        ):
            return (
                logits.float().contiguous(),
                features.float().contiguous() if cache_features else None,
            )
        raise RuntimeError("Teacher logits cache exists but its contract is invalid")

    logits = torch.empty((len(loader.dataset), class_count), dtype=torch.float32)
    features = (
        torch.empty((len(loader.dataset), 1792), dtype=torch.float32)
        if cache_features
        else None
    )
    model.eval()
    with torch.no_grad():
        for images, _targets, indices in loader:
            images = images.to(
                device=device,
                non_blocking=True,
                memory_format=(
                    torch.channels_last if channels_last else torch.contiguous_format
                ),
            )
            with torch.cuda.amp.autocast(enabled=use_amp):
                if cache_features:
                    values, pooled = _forward_with_pooled_features(model, images)
                else:
                    values = model(images)
            logits[indices] = values.float().cpu()
            if features is not None:
                features[indices] = pooled.float().cpu()
    if not torch.isfinite(logits).all():
        raise RuntimeError("Teacher logits cache contains non-finite values")
    if features is not None and not torch.isfinite(features).all():
        raise RuntimeError("Teacher feature cache contains non-finite values")
    payload: dict[str, object] = {"contract": contract, "logits": logits}
    if features is not None:
        payload["features"] = features
    atomic_torch_save(payload, cache_path)
    return logits, features


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None,
    *,
    scaler: torch.cuda.amp.GradScaler | None,
    use_amp: bool,
    channels_last: bool,
    cached_teacher_logits: torch.Tensor | None,
    label_smoothing: float,
    distillation_alpha: float,
    distillation_temperature: float,
    cached_teacher_features: torch.Tensor | None = None,
    feature_distillation_weight: float = 0.0,
) -> tuple[float, float]:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    correct = 0
    count = 0
    for images, targets, indices in loader:
        images = images.to(
            device=device,
            non_blocking=True,
            memory_format=(
                torch.channels_last if channels_last else torch.contiguous_format
            ),
        )
        targets = targets.to(device, non_blocking=True)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training), torch.cuda.amp.autocast(enabled=use_amp):
            use_feature_distillation = (
                training and cached_teacher_features is not None
            )
            if use_feature_distillation:
                logits, student_features = _forward_with_pooled_features(model, images)
            else:
                logits = model(images)
            if training and cached_teacher_logits is not None:
                teacher_logits = cached_teacher_logits[indices].to(
                    device, non_blocking=True
                )
                loss = reid_distillation_loss(
                    logits,
                    targets,
                    label_smoothing=label_smoothing,
                    teacher_logits=teacher_logits,
                    alpha=distillation_alpha,
                    temperature=distillation_temperature,
                )
                if use_feature_distillation:
                    teacher_features = cached_teacher_features[indices].to(
                        device, non_blocking=True
                    )
                    loss = loss + feature_distillation_weight * (
                        reid_feature_alignment_loss(
                            student_features.float(), teacher_features.float()
                        )
                    )
            else:
                loss = criterion(logits, targets)
        if training:
            if scaler is not None and scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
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
    selected_modes = sum(
        map(
            bool,
            (
                args.initial_checkpoint,
                args.resume_checkpoint,
                args.imagenet_checkpoint,
                args.random_initialization,
            ),
        )
    )
    if selected_modes != 1:
        raise ValueError(
            "Specify exactly one of initial-checkpoint, resume-checkpoint, "
            "imagenet-checkpoint, or random-initialization"
        )
    if args.imagenet_checkpoint and not args.imagenet_checkpoint.is_file():
        raise FileNotFoundError(args.imagenet_checkpoint)
    if args.teacher_checkpoint and not args.teacher_checkpoint.is_file():
        raise FileNotFoundError(args.teacher_checkpoint)
    if (
        args.epochs < 1
        or args.batch_size < 1
        or args.learning_rate <= 0
        or args.epoch_repeat_factor < 1
    ):
        raise ValueError("epochs, batch-size and learning-rate must be positive")
    if args.workers < 0 or min(args.prefetch_factor, args.checkpoint_every) < 1:
        raise ValueError(
            "workers must be non-negative; prefetch-factor and checkpoint-every "
            "must be positive"
        )
    if args.teacher_checkpoint:
        args.teacher_checkpoint = args.teacher_checkpoint.resolve()
        if not 0 < args.distillation_alpha < 1:
            raise ValueError("teacher-checkpoint requires distillation-alpha in (0,1)")
        if args.distillation_temperature <= 0:
            raise ValueError("distillation-temperature must be positive")
        if args.feature_distillation_weight < 0:
            raise ValueError("feature-distillation-weight must be non-negative")
        if not args.no_horizontal_flip:
            raise ValueError(
                "teacher distillation requires --no-horizontal-flip so cached logits "
                "match training images"
            )
        if args.augmentation_profile != "legacy" or args.epoch_repeat_factor != 1:
            raise ValueError(
                "cached teacher distillation requires legacy transforms and "
                "epoch-repeat-factor=1"
            )
    elif args.distillation_alpha != 0 or args.feature_distillation_weight != 0:
        raise ValueError(
            "distillation-alpha and feature-distillation-weight require teacher-checkpoint"
        )
    training_hyperparameters = {
        "batch_size": args.batch_size,
        "workers": args.workers,
        "amp": args.amp,
        "channels_last": args.channels_last,
        "allow_tf32": args.allow_tf32,
        "cudnn_benchmark": args.cudnn_benchmark,
        "prefetch_factor": args.prefetch_factor,
        "teacher_checkpoint": (
            str(args.teacher_checkpoint) if args.teacher_checkpoint else None
        ),
        "distillation_alpha": args.distillation_alpha,
        "distillation_temperature": args.distillation_temperature,
        "learning_rate": args.learning_rate,
        "backbone_learning_rate": args.backbone_learning_rate,
        "weight_decay": args.weight_decay,
        "label_smoothing": args.label_smoothing,
        "horizontal_flip": not args.no_horizontal_flip,
        "freeze_backbone": args.freeze_backbone,
        "random_seed": args.random_seed,
        "optimizer": "Adam",
        "input_size": [224, 224],
    }
    # 权重为0时不写入旧断点超参数契约，保证当前logit-only任务可由新代码恢复。
    if args.feature_distillation_weight > 0:
        training_hyperparameters["feature_distillation_weight"] = (
            args.feature_distillation_weight
        )
    if args.augmentation_profile != "legacy" or args.epoch_repeat_factor != 1:
        training_hyperparameters.update(
            {
                "augmentation_profile": args.augmentation_profile,
                "random_rotation_degrees": args.random_rotation_degrees,
                "horizontal_flip_probability": args.horizontal_flip_probability,
                "vertical_flip_probability": args.vertical_flip_probability,
                "random_crop_padding": args.random_crop_padding,
                "epoch_repeat_factor": args.epoch_repeat_factor,
            }
        )
    random.seed(args.random_seed)
    np.random.seed(args.random_seed)
    torch.manual_seed(args.random_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.random_seed)
    args.manifest = args.manifest.resolve()
    rows, classes = read_manifest(args.manifest)
    manifest_fingerprint = {
        "path": str(args.manifest),
        "size_bytes": args.manifest.stat().st_size,
        "sha256": file_sha256(args.manifest),
    }
    class_to_index = {name: index for index, name in enumerate(classes)}
    train_transform, val_transform = build_reid_transforms(args)
    train_rows = [row for row in rows if row["split"] == "train"]
    val_rows = [row for row in rows if row["split"] == "val"]
    generator = torch.Generator().manual_seed(args.random_seed)
    loader_workers = {
        "num_workers": args.workers,
        "pin_memory": True,
        "persistent_workers": args.workers > 0,
    }
    if args.workers > 0:
        loader_workers["prefetch_factor"] = args.prefetch_factor
    train_dataset: Dataset = ManifestDataset(
        train_rows, class_to_index, train_transform
    )
    if args.epoch_repeat_factor > 1:
        train_dataset = RepeatedDataset(train_dataset, args.epoch_repeat_factor)
    loaders = {
        "train": DataLoader(
            train_dataset,
            batch_size=args.batch_size,
            shuffle=True,
            generator=generator,
            **loader_workers,
        ),
        "val": DataLoader(
            ManifestDataset(val_rows, class_to_index, val_transform),
            batch_size=args.batch_size,
            shuffle=False,
            **loader_workers,
        ),
    }
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA device requested but torch.cuda.is_available() is false")
    if args.amp and device.type != "cuda":
        raise ValueError("AMP acceleration requires a CUDA device")
    torch.backends.cudnn.benchmark = bool(args.cudnn_benchmark)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = bool(args.allow_tf32)
        torch.backends.cudnn.allow_tf32 = bool(args.allow_tf32)
    model = EfficientNet.from_name("efficientnet-b4", num_classes=len(classes))
    transfer_result = None
    initial_checkpoint = str(args.initial_checkpoint) if args.initial_checkpoint else None
    imagenet_checkpoint = (
        str(args.imagenet_checkpoint) if args.imagenet_checkpoint else None
    )
    initialization_mode = "random_all_parameters"
    root_initialization_mode = initialization_mode
    if args.initial_checkpoint:
        transfer_result = load_transfer_weights(model, args.initial_checkpoint)
        initialization_mode = "task_checkpoint"
        root_initialization_mode = initialization_mode
    elif args.imagenet_checkpoint:
        # 官方EfficientNet-PyTorch发布权重含1000类fc；身份任务固定为10类，因此仅加载
        # 骨干并严格要求缺失键恰为_fc.weight/_fc.bias。该模式不是任务checkpoint微调。
        load_pretrained_weights(
            model,
            "efficientnet-b4",
            weights_path=str(args.imagenet_checkpoint),
            load_fc=False,
            verbose=False,
        )
        transfer_result = {
            "source": str(args.imagenet_checkpoint),
            "model_name": "efficientnet-b4",
            "loaded": "ImageNet backbone and feature layers",
            "randomly_initialized": ["_fc.weight", "_fc.bias"],
        }
        initialization_mode = "imagenet_backbone_random_identity_head"
        root_initialization_mode = initialization_mode
    if args.freeze_backbone:
        for parameter in model.parameters():
            parameter.requires_grad = False
        for parameter in model._fc.parameters():
            parameter.requires_grad = True
    model.to(device)
    if args.channels_last:
        model.to(memory_format=torch.channels_last)
    teacher_model = None
    teacher_fingerprint = None
    if args.teacher_checkpoint:
        teacher_state = torch.load(args.teacher_checkpoint, map_location="cpu")
        teacher_state = teacher_state.get(
            "model_state", teacher_state.get("state_dict", teacher_state)
        )
        teacher_fc = (
            teacher_state.get("_fc.weight")
            if isinstance(teacher_state, dict)
            else None
        )
        if not isinstance(teacher_fc, torch.Tensor) or tuple(teacher_fc.shape) != (
            len(classes), 1792
        ):
            raise RuntimeError("Teacher checkpoint does not match ReID class contract")
        teacher_model = EfficientNet.from_name(
            "efficientnet-b4", num_classes=len(classes)
        )
        teacher_model.load_state_dict(teacher_state, strict=True)
        teacher_model.to(device).eval()
        if args.channels_last:
            teacher_model.to(memory_format=torch.channels_last)
        for parameter in teacher_model.parameters():
            parameter.requires_grad = False
        teacher_fingerprint = {
            "path": str(args.teacher_checkpoint),
            "size_bytes": args.teacher_checkpoint.stat().st_size,
            "sha256": file_sha256(args.teacher_checkpoint),
        }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    cached_teacher_logits = None
    cached_teacher_features = None
    teacher_cache_path = None
    if teacher_model is not None:
        # shuffle=False保证缓存行号与train_rows稳定对应；训练loader仍独立随机打乱。
        teacher_loader = DataLoader(
            ManifestDataset(train_rows, class_to_index, val_transform),
            batch_size=args.batch_size,
            shuffle=False,
            **loader_workers,
        )
        teacher_cache_path = args.output_dir / "teacher_logits_cache.pt"
        teacher_contract = {
            "manifest_fingerprint": manifest_fingerprint,
            "teacher_fingerprint": teacher_fingerprint,
            "class_names": classes,
            "transform": "resize224_imagenet_normalize_no_flip",
        }
        if args.feature_distillation_weight > 0:
            teacher_contract["feature_distillation"] = "pooled_features_v1"
        cached_teacher_logits, cached_teacher_features = teacher_logits_cache(
            model=teacher_model,
            loader=teacher_loader,
            device=device,
            use_amp=args.amp,
            channels_last=args.channels_last,
            cache_path=teacher_cache_path,
            contract=teacher_contract,
            class_count=len(classes),
            cache_features=args.feature_distillation_weight > 0,
        )
        del teacher_model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    if args.backbone_learning_rate is not None and args.backbone_learning_rate <= 0:
        raise ValueError("backbone-learning-rate must be positive when provided")
    if not 0 <= args.label_smoothing < 1:
        raise ValueError("label-smoothing must be in [0,1)")
    if args.backbone_learning_rate is not None and not args.freeze_backbone:
        head_parameters = list(model._fc.parameters())
        head_ids = {id(parameter) for parameter in head_parameters}
        backbone_parameters = [
            parameter
            for parameter in model.parameters()
            if parameter.requires_grad and id(parameter) not in head_ids
        ]
        optimizer = torch.optim.Adam(
            [
                {"params": backbone_parameters, "lr": args.backbone_learning_rate},
                {"params": head_parameters, "lr": args.learning_rate},
            ],
            weight_decay=args.weight_decay,
        )
    else:
        optimizer = torch.optim.Adam(
            [parameter for parameter in model.parameters() if parameter.requires_grad],
            lr=args.learning_rate,
            weight_decay=args.weight_decay,
        )
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    scaler = torch.cuda.amp.GradScaler(enabled=args.amp and device.type == "cuda")
    started_epoch = 0
    history: list[dict[str, float | int]] = []
    best_accuracy = -1.0
    selection_contract_migrated_from_legacy = False
    resume_selection_contract = SELECTION_INFERENCE_CONTRACT
    if args.resume_checkpoint:
        resume = torch.load(args.resume_checkpoint, map_location="cpu")
        if resume.get("manifest_fingerprint") != manifest_fingerprint:
            raise RuntimeError(
                "Resume checkpoint manifest content differs from current CLI manifest"
            )
        if resume.get("class_names") != classes:
            raise RuntimeError("Resume checkpoint identity classes differ from manifest")
        if resume.get("teacher_fingerprint") != teacher_fingerprint:
            raise RuntimeError("Resume checkpoint teacher content differs from current CLI")
        model.load_state_dict(resume["model_state"], strict=True)
        optimizer.load_state_dict(resume["optimizer_state"])
        saved_scaler = resume.get("scaler_state")
        if scaler.is_enabled():
            if not isinstance(saved_scaler, dict):
                raise RuntimeError("AMP resume checkpoint lacks scaler_state")
            scaler.load_state_dict(saved_scaler)
        started_epoch = int(resume["epoch"]) + 1
        history = list(resume.get("history", []))
        best_accuracy = float(resume.get("best_accuracy", -1.0))
        resume_selection_contract = str(
            resume.get("selection_inference_contract", "legacy_training_precision")
        )
        initial_checkpoint = resume.get("initial_checkpoint")
        imagenet_checkpoint = resume.get("imagenet_checkpoint")
        transfer_result = resume.get("transfer_load_result")
        if bool(resume.get("freeze_backbone", False)) != args.freeze_backbone:
            raise RuntimeError("Resume checkpoint freeze_backbone setting differs from CLI")
        saved_hyperparameters = resume.get("training_hyperparameters")
        if (
            saved_hyperparameters is not None
            and saved_hyperparameters != training_hyperparameters
        ):
            raise RuntimeError(
                "Resume checkpoint training hyperparameters differ from CLI: "
                f"saved={saved_hyperparameters}, current={training_hyperparameters}"
            )
        initialization_mode = "resume_checkpoint"
        root_initialization_mode = str(
            resume.get(
                "root_initialization_mode",
                resume.get("initialization_mode", "unknown_before_resume"),
            )
        )
    if started_epoch >= args.epochs:
        raise RuntimeError("Resume checkpoint already reached requested epoch count")
    # 单独保留contiguous模型副本。训练模型的参数格式不能每轮来回转换，否则
    # 会改变优化器张量布局；这里仅做设备内权重复制且不参与反向传播。
    validation_model = EfficientNet.from_name(
        "efficientnet-b4", num_classes=len(classes)
    ).to(device).eval()
    for parameter in validation_model.parameters():
        parameter.requires_grad = False
    if resume_selection_contract != SELECTION_INFERENCE_CONTRACT:
        legacy_best = args.output_dir / "best_model_state.pt"
        if not legacy_best.is_file():
            raise RuntimeError(
                "Legacy ReID resume checkpoint lacks best_model_state.pt required "
                "to migrate validation precision"
            )
        legacy_state = torch.load(legacy_best, map_location="cpu")
        legacy_state = legacy_state.get(
            "model_state", legacy_state.get("state_dict", legacy_state)
        )
        validation_model.load_state_dict(legacy_state, strict=True)
        _, best_accuracy = run_epoch(
            validation_model,
            loaders["val"],
            criterion,
            device,
            None,
            scaler=None,
            use_amp=False,
            channels_last=False,
            cached_teacher_logits=None,
            label_smoothing=args.label_smoothing,
            distillation_alpha=0.0,
            distillation_temperature=args.distillation_temperature,
            cached_teacher_features=None,
            feature_distillation_weight=0.0,
        )
        selection_contract_migrated_from_legacy = True
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = time.time()
    for epoch in range(started_epoch, args.epochs):
        train_loss, train_accuracy = run_epoch(
            model, loaders["train"], criterion, device, optimizer,
            scaler=scaler, use_amp=scaler.is_enabled(),
            channels_last=args.channels_last,
            cached_teacher_logits=cached_teacher_logits,
            label_smoothing=args.label_smoothing,
            distillation_alpha=args.distillation_alpha,
            distillation_temperature=args.distillation_temperature,
            cached_teacher_features=cached_teacher_features,
            feature_distillation_weight=args.feature_distillation_weight,
        )
        validation_model.load_state_dict(model.state_dict(), strict=True)
        val_loss, val_accuracy = run_epoch(
            validation_model, loaders["val"], criterion, device, None,
            scaler=None, use_amp=False,
            channels_last=False,
            cached_teacher_logits=None,
            label_smoothing=args.label_smoothing,
            distillation_alpha=0.0,
            distillation_temperature=args.distillation_temperature,
            cached_teacher_features=None,
            feature_distillation_weight=0.0,
        )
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
            "scaler_state": scaler.state_dict() if scaler.is_enabled() else None,
            "class_names": classes,
            "history": history,
            "best_accuracy": max(best_accuracy, val_accuracy),
            "initial_checkpoint": initial_checkpoint,
            "imagenet_checkpoint": imagenet_checkpoint,
            "transfer_load_result": transfer_result,
            "freeze_backbone": args.freeze_backbone,
            "training_hyperparameters": training_hyperparameters,
            "initialization_mode": initialization_mode,
            "root_initialization_mode": root_initialization_mode,
            "manifest_fingerprint": manifest_fingerprint,
            "teacher_fingerprint": teacher_fingerprint,
            "selection_inference_contract": SELECTION_INFERENCE_CONTRACT,
        }
        # 完整优化器断点写NAS较慢；允许降低频率，但最终轮无条件保存，且best仍按提升保存。
        if (epoch + 1) % args.checkpoint_every == 0 or epoch + 1 == args.epochs:
            atomic_torch_save(
                checkpoint, args.output_dir / "last_training_checkpoint.pt"
            )
        if val_accuracy > best_accuracy:
            best_accuracy = val_accuracy
            atomic_torch_save(model.state_dict(), args.output_dir / "best_model_state.pt")
        print(json.dumps(record), flush=True)
    atomic_torch_save(model.state_dict(), args.output_dir / "final_model_state.pt")
    with (args.output_dir / "history.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    plot_training_history(history, args.output_dir / "reid_training_curve.png")
    summary = {
        "success": True,
        "manifest": str(args.manifest),
        "manifest_fingerprint": manifest_fingerprint,
        "class_names": classes,
        "class_to_index": class_to_index,
        "train_counts": dict(Counter(row["label"] for row in train_rows)),
        "val_counts": dict(Counter(row["label"] for row in val_rows)),
        "base_train_sample_count": len(train_rows),
        "effective_train_sample_count_per_epoch": len(train_dataset),
        "epoch_repeat_factor": args.epoch_repeat_factor,
        "augmentation_profile": args.augmentation_profile,
        "augmentation_parameters": (
            {
                "random_rotation_degrees": args.random_rotation_degrees,
                "horizontal_flip_probability": args.horizontal_flip_probability,
                "vertical_flip_probability": args.vertical_flip_probability,
                "random_crop_padding": args.random_crop_padding,
            }
            if args.augmentation_profile == "official_pyd_structure"
            else {"horizontal_flip": not args.no_horizontal_flip}
        ),
        "epochs": args.epochs,
        "best_val_accuracy": best_accuracy,
        "final_metrics": history[-1],
        "freeze_backbone": args.freeze_backbone,
        "backbone_learning_rate": args.backbone_learning_rate,
        "learning_rate": args.learning_rate,
        "label_smoothing": args.label_smoothing,
        "horizontal_flip": not args.no_horizontal_flip,
        "weight_decay": args.weight_decay,
        "batch_size": args.batch_size,
        "workers": args.workers,
        "amp": args.amp,
        "channels_last": args.channels_last,
        "allow_tf32": args.allow_tf32,
        "cudnn_benchmark": args.cudnn_benchmark,
        "prefetch_factor": args.prefetch_factor,
        "checkpoint_every": args.checkpoint_every,
        "teacher_fingerprint": teacher_fingerprint,
        "teacher_logits_cache": (
            str(teacher_cache_path) if teacher_cache_path else None
        ),
        "feature_distillation_weight": args.feature_distillation_weight,
        "teacher_feature_cache": (
            str(teacher_cache_path)
            if cached_teacher_features is not None and teacher_cache_path
            else None
        ),
        "selection_inference_contract": SELECTION_INFERENCE_CONTRACT,
        "selection_contract_migrated_from_legacy": (
            selection_contract_migrated_from_legacy
        ),
        "random_seed": args.random_seed,
        "training_hyperparameters": training_hyperparameters,
        "initial_checkpoint": initial_checkpoint,
        "imagenet_checkpoint": imagenet_checkpoint,
        "initialization_mode": initialization_mode,
        "root_initialization_mode": root_initialization_mode,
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
            "reid_training_curve.png",
            *(["teacher_logits_cache.pt"] if teacher_cache_path else []),
        ],
    }
    (args.output_dir / "training_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
