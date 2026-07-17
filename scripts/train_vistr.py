#!/usr/bin/env python3
"""Single-GPU Linux fine-tuning for the released SBeA VisTR model."""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset


ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, default=ROOT)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--initial-checkpoint", type=Path)
    parser.add_argument("--resume-checkpoint", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--maximum-samples", type=int)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--backbone-learning-rate", type=float)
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


def main() -> int:
    args = parse_args()
    if bool(args.initial_checkpoint) == bool(args.resume_checkpoint):
        raise ValueError("Specify exactly one of initial-checkpoint or resume-checkpoint")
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

    checkpoint_path = args.resume_checkpoint or args.initial_checkpoint
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    if "model" not in checkpoint or "args" not in checkpoint:
        raise RuntimeError("VisTR checkpoint must contain model and args")
    model_args = checkpoint["args"]
    model_args.device = args.device
    model_args.dataset_file = "ytvos"
    model_args.ytvos_path = str(args.dataset_root)
    model_args.masks = True
    model_args.batch_size = args.batch_size
    model_args.num_workers = args.workers
    random.seed(args.random_seed)
    np.random.seed(args.random_seed)
    torch.manual_seed(args.random_seed)
    torch.cuda.manual_seed_all(args.random_seed)

    model, criterion, _ = build_model(model_args)
    load_result = model.load_state_dict(checkpoint["model"], strict=True)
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
    generator = torch.Generator().manual_seed(args.random_seed)
    sampler = torch.utils.data.RandomSampler(dataset, generator=generator)
    batch_sampler = torch.utils.data.BatchSampler(
        sampler, args.batch_size, drop_last=True
    )
    loader = DataLoader(
        dataset,
        batch_sampler=batch_sampler,
        collate_fn=utils.collate_fn,
        num_workers=args.workers,
        pin_memory=True,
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
    if args.resume_checkpoint:
        if "optimizer" not in checkpoint or "lr_scheduler" not in checkpoint:
            raise RuntimeError("Resume checkpoint lacks optimizer or lr_scheduler")
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["lr_scheduler"])
        start_epoch = int(checkpoint["epoch"]) + 1
    if start_epoch >= args.epochs:
        raise RuntimeError("Resume checkpoint already reached requested epoch count")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    history = []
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
        history.append({"epoch": epoch, **{key: float(value) for key, value in stats.items()}})
        output = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "lr_scheduler": scheduler.state_dict(),
            "epoch": epoch,
            "args": model_args,
        }
        temporary = args.output_dir / "checkpoint.pth.tmp"
        torch.save(output, temporary)
        temporary.replace(args.output_dir / "checkpoint.pth")
    summary = {
        "success": True,
        "dataset_root": str(args.dataset_root),
        "dataset_samples": len(dataset),
        "initial_checkpoint": str(args.initial_checkpoint) if args.initial_checkpoint else None,
        "resume_checkpoint": str(args.resume_checkpoint) if args.resume_checkpoint else None,
        "load_result": str(load_result),
        "epochs_requested": args.epochs,
        "start_epoch": start_epoch,
        "history": history,
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device),
        "peak_gpu_memory_bytes": torch.cuda.max_memory_allocated(device),
        "elapsed_seconds": time.time() - started,
        "output_files": ["checkpoint.pth"],
    }
    (args.output_dir / "training_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
