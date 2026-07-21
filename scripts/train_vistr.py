#!/usr/bin/env python3
"""Single-GPU Linux fine-tuning for the released SBeA VisTR model."""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sbea_linux.training.vistr_checkpoint import (
    append_vistr_history,
    listed_vistr_checkpoints,
    validate_vistr_resume_metadata,
    vistr_epoch_checkpoint_name,
)
from sbea_linux.training.vistr_initialization import (
    apply_coco_pretrained_weights,
    sha256_file,
)
from sbea_linux.training.vistr_visualization import write_vistr_training_curve
from sbea_linux.training.vistr_instances import (
    configure_instances_per_frame,
    load_task_weights_with_query_resize,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, default=ROOT)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--initial-checkpoint", type=Path)
    parser.add_argument("--resume-checkpoint", type=Path)
    parser.add_argument(
        "--random-initialization",
        action="store_true",
        help="不加载 VisTR 任务权重；骨干仍遵循官方模型构建逻辑",
    )
    parser.add_argument(
        "--architecture-checkpoint",
        type=Path,
        help="仅读取发布权重中的 args 以还原网络结构，不读取 model 权重",
    )
    parser.add_argument(
        "--coco-pretrained-checkpoint",
        type=Path,
        help="按发布main.py规则加载384维COCO VisTR权重并重置SBeA任务头",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--maximum-samples", type=int)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--backbone-learning-rate", type=float)
    parser.add_argument(
        "--instances-per-frame",
        type=int,
        help="每帧动物实例数；同时设置num_queries和matcher num_out",
    )
    parser.add_argument("--random-seed", type=int, default=42)
    return parser.parse_args()


def register_release_namespaces(tracker_root: Path, vistr_root: Path) -> None:
    import pycocotools._mask as compiled_mask

    sys.path.insert(0, str(tracker_root))
    sys.path.insert(0, str(vistr_root))
    for module_name, module_path in {
        "SocialBehaviorAtlas": tracker_root / "SocialBehaviorAtlas",
        "SocialBehaviorAtlas.train_utils": tracker_root / "SocialBehaviorAtlas" / "train_utils",
        "SocialBehaviorAtlas.train_utils.vistr": vistr_root,
    }.items():
        module = types.ModuleType(module_name)
        module.__path__ = [str(module_path)]
        sys.modules[module_name] = module
    # The release bundles Python 3.7/3.8 Linux extensions and a Windows pyd.
    # Reuse the ABI-compatible Python 3.9 extension already validated in this env.
    sys.modules[
        "SocialBehaviorAtlas.train_utils.vistr.pycocotools._mask"
    ] = compiled_mask


def atomic_json(path: Path, payload: dict) -> None:
    """避免中断时留下可被误读为完整摘要的半个JSON。"""

    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def save_checkpoint_with_latest(payload: dict, output_dir: Path, epoch: int) -> Path:
    """原子保存按epoch命名的断点，并用硬链接/复制更新latest别名。"""

    named = output_dir / vistr_epoch_checkpoint_name(epoch)
    named_temporary = named.with_suffix(named.suffix + ".tmp")
    torch.save(payload, named_temporary)
    os.replace(named_temporary, named)
    latest = output_dir / "checkpoint.pth"
    latest_temporary = output_dir / "checkpoint.pth.tmp"
    if latest_temporary.exists():
        latest_temporary.unlink()
    try:
        os.link(named, latest_temporary)
    except OSError:
        shutil.copyfile(named, latest_temporary)
    os.replace(latest_temporary, latest)
    return named


def main() -> int:
    args = parse_args()
    selected_modes = sum(
        map(
            bool,
            (
                args.initial_checkpoint,
                args.resume_checkpoint,
                args.random_initialization,
                args.coco_pretrained_checkpoint,
            ),
        )
    )
    if selected_modes != 1:
        raise ValueError(
            "Specify exactly one of initial-checkpoint, resume-checkpoint, "
            "coco-pretrained-checkpoint, or random-initialization"
        )
    needs_architecture = bool(args.random_initialization or args.coco_pretrained_checkpoint)
    if needs_architecture != bool(args.architecture_checkpoint):
        raise ValueError(
            "architecture-checkpoint is required exactly for random or COCO initialization"
        )
    if args.epochs < 1 or args.batch_size < 1 or args.workers < 0:
        raise ValueError("epochs/batch-size must be positive and workers non-negative")
    if not args.device.startswith("cuda:") or not torch.cuda.is_available():
        raise RuntimeError("VisTR training requires an available CUDA device")
    tracker_root = args.repo / "SBeA_tracker" / "SBeA-Windows-main"
    vistr_root = tracker_root / "SocialBehaviorAtlas" / "train_utils" / "vistr"
    register_release_namespaces(tracker_root, vistr_root)
    import SocialBehaviorAtlas.train_utils.vistr.util.misc as utils
    from SocialBehaviorAtlas.train_utils.vistr.datasets import build_dataset
    from SocialBehaviorAtlas.train_utils.vistr.engine import train_one_epoch
    from SocialBehaviorAtlas.train_utils.vistr.models import build_model
    from sbea_linux.training import install_batched_vistr_forward

    checkpoint_path = (
        args.resume_checkpoint or args.initial_checkpoint or args.architecture_checkpoint
    )
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    if "args" not in checkpoint:
        raise RuntimeError("VisTR checkpoint must contain architecture args")
    if not needs_architecture and "model" not in checkpoint:
        raise RuntimeError("VisTR task/resume checkpoint must contain model weights")
    model_args = checkpoint["args"]
    model_args.device = args.device
    model_args.dataset_file = "ytvos"
    model_args.ytvos_path = str(args.dataset_root)
    model_args.masks = True
    model_args.batch_size = args.batch_size
    model_args.num_workers = args.workers
    instance_contract = configure_instances_per_frame(
        model_args,
        args.instances_per_frame,
        allow_resize=not bool(args.resume_checkpoint),
    )
    random.seed(args.random_seed)
    np.random.seed(args.random_seed)
    torch.manual_seed(args.random_seed)
    torch.cuda.manual_seed_all(args.random_seed)

    model, criterion, _ = build_model(model_args)
    # 发布版掩码头把 batch 硬编码成 1。这里仅替换当前 Linux 训练模型实例，
    # 不修改官方目录；batch=1 与官方排列一致，batch>1 则保留真实批维。
    batch_compatibility = install_batched_vistr_forward(model)
    if args.random_initialization:
        # architecture_checkpoint 只用于恢复发布版的层数、维度、query 和 clip 长度。
        # 这里故意不访问 checkpoint["model"]，从而保证任务权重没有参与训练。
        load_result = "task_weights_skipped; architecture args only"
        initialization_mode = "random_task_model_official_backbone_policy"
        coco_initialization = None
    elif args.coco_pretrained_checkpoint:
        # 忠实复现发布main.py：加载384维COCO模型，删除分类/query头，其他键strict=False。
        # 独立契约会拒绝任何超出发布版4个旧mask键/20个新任务键的差异。
        coco_initialization = apply_coco_pretrained_weights(
            model, args.coco_pretrained_checkpoint
        )
        load_result = coco_initialization
        initialization_mode = "official_coco_pretrained_sbea_heads_reset"
    elif args.resume_checkpoint:
        load_result = str(model.load_state_dict(checkpoint["model"], strict=True))
        initialization_mode = "resume_checkpoint"
        coco_initialization = None
    else:
        load_result = load_task_weights_with_query_resize(model, checkpoint["model"])
        initialization_mode = "task_checkpoint"
        coco_initialization = None
    device = torch.device(args.device)
    model.to(device)
    criterion.to(device)
    dataset = build_dataset(image_set="train", args=model_args)
    if args.maximum_samples is not None:
        if args.maximum_samples < 1:
            raise ValueError("maximum-samples must be positive")
        dataset = Subset(dataset, range(min(args.maximum_samples, len(dataset))))
    if len(dataset) < args.batch_size:
        raise RuntimeError("Training dataset is smaller than the batch size")
    # 采样顺序与DataLoader worker种子使用两个独立生成器；两者都写进断点，才能保证
    # 中断恢复不会重复epoch-0顺序或悄悄改变随机增强。
    sampler_generator = torch.Generator().manual_seed(args.random_seed)
    worker_generator = torch.Generator().manual_seed(args.random_seed + 1)
    sampler = torch.utils.data.RandomSampler(dataset, generator=sampler_generator)
    batch_sampler = torch.utils.data.BatchSampler(
        sampler, args.batch_size, drop_last=True
    )
    loader = DataLoader(
        dataset,
        batch_sampler=batch_sampler,
        collate_fn=utils.collate_fn,
        num_workers=args.workers,
        pin_memory=True,
        generator=worker_generator,
    )
    learning_rate = args.learning_rate or float(getattr(model_args, "lr", 1e-4))
    backbone_learning_rate = args.backbone_learning_rate or float(
        getattr(model_args, "lr_backbone", 1e-5)
    )
    parameters = [
        {
            "params": [
                value
                for name, value in model.named_parameters()
                if "backbone" not in name and value.requires_grad
            ]
        },
        {
            "params": [
                value
                for name, value in model.named_parameters()
                if "backbone" in name and value.requires_grad
            ],
            "lr": backbone_learning_rate,
        },
    ]
    optimizer = torch.optim.AdamW(
        parameters,
        lr=learning_rate,
        weight_decay=float(getattr(model_args, "weight_decay", 1e-4)),
    )
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, int(getattr(model_args, "lr_drop", 12))
    )
    start_epoch = 0
    history: list[dict] = []
    previous_elapsed_seconds = 0.0
    training_provenance = {
        "root_initialization_mode": initialization_mode,
        "root_initial_checkpoint": (
            str(args.initial_checkpoint) if args.initial_checkpoint else None
        ),
        "architecture_checkpoint": (
            str(args.architecture_checkpoint) if args.architecture_checkpoint else None
        ),
        "architecture_checkpoint_sha256": (
            sha256_file(args.architecture_checkpoint.resolve())
            if args.architecture_checkpoint
            else None
        ),
        "coco_pretrained_checkpoint": (
            str(args.coco_pretrained_checkpoint.resolve())
            if args.coco_pretrained_checkpoint
            else None
        ),
        "coco_initialization": coco_initialization,
        "random_seed": args.random_seed,
        "instance_contract": instance_contract,
    }
    if args.resume_checkpoint:
        if "optimizer" not in checkpoint or "lr_scheduler" not in checkpoint:
            raise RuntimeError("Resume checkpoint lacks optimizer or lr_scheduler")
        try:
            history = validate_vistr_resume_metadata(checkpoint)
        except ValueError as error:
            raise RuntimeError(str(error)) from error
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["lr_scheduler"])
        start_epoch = int(checkpoint["epoch"]) + 1
        previous_elapsed_seconds = float(checkpoint["training_elapsed_seconds"])
        training_provenance = dict(checkpoint["training_provenance"])
        sampler_generator.set_state(checkpoint["sampler_generator_state"])
        worker_generator.set_state(checkpoint["worker_generator_state"])
        # 模型/数据集构建本身会消耗随机数；因此必须在全部构建结束、正式迭代之前恢复。
        random.setstate(checkpoint["python_random_state"])
        np.random.set_state(checkpoint["numpy_random_state"])
        torch.set_rng_state(checkpoint["torch_rng_state"])
        torch.cuda.set_rng_state_all(checkpoint["cuda_rng_state_all"])
    if start_epoch >= args.epochs:
        raise RuntimeError("Resume checkpoint already reached requested epoch count")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.cuda.reset_peak_memory_stats(device)
    started = time.time()
    for epoch in range(start_epoch, args.epochs):
        stats = train_one_epoch(
            model,
            criterion,
            loader,
            optimizer,
            device,
            epoch,
            float(getattr(model_args, "clip_max_norm", 0.1)),
        )
        scheduler.step()
        history = append_vistr_history(history, epoch=epoch, stats=stats)
        elapsed_seconds = previous_elapsed_seconds + time.time() - started
        output = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "lr_scheduler": scheduler.state_dict(),
            "epoch": epoch,
            "args": model_args,
            "training_history": history,
            "training_elapsed_seconds": elapsed_seconds,
            "training_provenance": training_provenance,
            "sampler_generator_state": sampler_generator.get_state(),
            "worker_generator_state": worker_generator.get_state(),
            "python_random_state": random.getstate(),
            "numpy_random_state": np.random.get_state(),
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_state_all": torch.cuda.get_rng_state_all(),
        }
        save_checkpoint_with_latest(output, args.output_dir, epoch)
        # 每轮都写进度摘要；只有全部目标epoch完成后success才为true。
        progress = {
            "success": epoch + 1 == args.epochs,
            "completed_epochs": epoch + 1,
            "epochs_requested": args.epochs,
            "history": history,
            "elapsed_seconds": elapsed_seconds,
            "latest_checkpoint": "checkpoint.pth",
            "epoch_checkpoints": listed_vistr_checkpoints(args.output_dir),
            "training_curve": "vistr_training_curve.png",
        }
        write_vistr_training_curve(
            history, args.output_dir / "vistr_training_curve.png"
        )
        atomic_json(args.output_dir / "training_progress.json", progress)
    summary = {
        "success": True,
        "dataset_root": str(args.dataset_root),
        "dataset_samples": len(dataset),
        "initial_checkpoint": str(args.initial_checkpoint) if args.initial_checkpoint else None,
        "resume_checkpoint": str(args.resume_checkpoint) if args.resume_checkpoint else None,
        "architecture_checkpoint": (
            str(args.architecture_checkpoint) if args.architecture_checkpoint else None
        ),
        "coco_pretrained_checkpoint": (
            str(args.coco_pretrained_checkpoint.resolve())
            if args.coco_pretrained_checkpoint
            else None
        ),
        "initialization_mode": initialization_mode,
        "instance_contract": instance_contract,
        "load_result": load_result,
        "batch_compatibility": batch_compatibility,
        "epochs_requested": args.epochs,
        "start_epoch": start_epoch,
        "history": history,
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device),
        "peak_gpu_memory_bytes": torch.cuda.max_memory_allocated(device),
        "elapsed_seconds": previous_elapsed_seconds + time.time() - started,
        "new_run_elapsed_seconds": time.time() - started,
        "training_provenance": training_provenance,
        "output_files": [
            "checkpoint.pth",
            "vistr_training_curve.png",
            *listed_vistr_checkpoints(args.output_dir),
        ],
    }
    atomic_json(args.output_dir / "training_summary.json", summary)
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
