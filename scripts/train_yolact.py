#!/usr/bin/env python3
"""Single-GPU YOLACT++ training using the released model, data and loss code."""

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
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, default=ROOT)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--initial-checkpoint", type=Path)
    parser.add_argument("--resume-checkpoint", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--iterations", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--random-seed", type=int, default=42)
    return parser.parse_args()


def register_namespaces(tracker_root: Path, yolact_root: Path) -> None:
    import pycocotools._mask as compiled_mask

    sys.path[:0] = [str(yolact_root / "external" / "DCNv2"), str(yolact_root), str(tracker_root)]
    for name, path in {
        "SocialBehaviorAtlas": tracker_root / "SocialBehaviorAtlas",
        "SocialBehaviorAtlas.train_utils": tracker_root / "SocialBehaviorAtlas" / "train_utils",
        "SocialBehaviorAtlas.train_utils.yolact": yolact_root,
        "SocialBehaviorAtlas.train_utils.vistr": tracker_root / "SocialBehaviorAtlas" / "train_utils" / "vistr",
    }.items():
        module = types.ModuleType(name)
        module.__path__ = [str(path)]
        sys.modules[name] = module
    sys.modules[
        "SocialBehaviorAtlas.train_utils.vistr.pycocotools._mask"
    ] = compiled_mask


def atomic_torch_save(payload: object, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def main() -> int:
    args = parse_args()
    if bool(args.initial_checkpoint) == bool(args.resume_checkpoint):
        raise ValueError("Specify exactly one initial-checkpoint or resume-checkpoint")
    if args.iterations < 1 or args.batch_size < 1 or args.workers < 0:
        raise ValueError("iterations/batch-size must be positive and workers non-negative")
    if args.learning_rate <= 0 or not args.device.startswith("cuda:") or not torch.cuda.is_available():
        raise RuntimeError("YOLACT training requires positive learning rate and CUDA")
    tracker_root = args.repo / "SBeA_tracker" / "SBeA-Windows-main"
    yolact_root = tracker_root / "SocialBehaviorAtlas" / "train_utils" / "yolact"
    register_namespaces(tracker_root, yolact_root)
    from SocialBehaviorAtlas.train_utils.yolact.data import (
        COCO_CLASSES, COCODetection, MEANS, detection_collate,
    )
    from SocialBehaviorAtlas.train_utils.yolact.data.config import Config, cfg
    from SocialBehaviorAtlas.train_utils.yolact.layers.modules import MultiBoxLoss
    from SocialBehaviorAtlas.train_utils.yolact.utils.augmentations import SSDAugmentation
    from SocialBehaviorAtlas.train_utils.yolact.yolact import Yolact

    image_root = args.dataset_root / "images"
    train_info = args.dataset_root / "annotations" / "instances_train.json"
    if not image_root.is_dir() or not train_info.is_file():
        raise RuntimeError("YOLACT dataset lacks images/annotations/instances_train.json")
    cfg.dataset = Config({
        "name": "SBeA COCO instance dataset", "train_images": str(image_root),
        "train_info": str(train_info), "valid_images": str(image_root),
        "valid_info": str(args.dataset_root / "annotations" / "instances_valid.json"),
        # Keep the released 81-class head; category 1 maps to foreground channel 0.
        "has_gt": True, "class_names": COCO_CLASSES, "label_map": None,
    })
    cfg.name = "sbea_yolact_plus_resnet50"
    cfg.freeze_bn = True
    cfg.mask_proto_debug = False
    random.seed(args.random_seed)
    np.random.seed(args.random_seed)
    torch.manual_seed(args.random_seed)
    torch.cuda.manual_seed_all(args.random_seed)
    device = torch.device(args.device)
    dataset = COCODetection(
        image_path=str(image_root), info_file=str(train_info), transform=SSDAugmentation(MEANS)
    )
    if len(dataset) < args.batch_size:
        raise RuntimeError(f"YOLACT train images {len(dataset)} < batch size {args.batch_size}")
    generator = torch.Generator().manual_seed(args.random_seed)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True,
                        num_workers=args.workers, collate_fn=detection_collate,
                        pin_memory=True, generator=generator, drop_last=True)
    net = Yolact().to(device)
    net.train()
    optimizer = torch.optim.SGD(net.parameters(), lr=args.learning_rate,
                                momentum=args.momentum, weight_decay=args.weight_decay)
    start_iteration = 0
    load_result = None
    if args.initial_checkpoint:
        state = torch.load(args.initial_checkpoint, map_location="cpu")
        load_result = str(net.load_state_dict(state, strict=True))
    else:
        payload = torch.load(args.resume_checkpoint, map_location="cpu")
        if payload.get("config_name") != cfg.name or payload.get("num_classes") != cfg.num_classes:
            raise RuntimeError("YOLACT resume checkpoint configuration differs")
        load_result = str(net.load_state_dict(payload["model_state"], strict=True))
        optimizer.load_state_dict(payload["optimizer_state"])
        start_iteration = int(payload["iteration"])
    criterion = MultiBoxLoss(
        num_classes=cfg.num_classes, pos_threshold=cfg.positive_iou_threshold,
        neg_threshold=cfg.negative_iou_threshold, negpos_ratio=cfg.ohem_negpos_ratio,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    history = []
    iterator = iter(loader)
    torch.cuda.reset_peak_memory_stats(device)
    started = time.time()
    for offset in range(args.iterations):
        try:
            images, (targets, masks, num_crowds) = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            images, (targets, masks, num_crowds) = next(iterator)
        images = torch.stack([image.to(device, non_blocking=True) for image in images])
        targets = [target.to(device, non_blocking=True) for target in targets]
        masks = [mask.to(device, non_blocking=True) for mask in masks]
        optimizer.zero_grad(set_to_none=True)
        predictions = net(images)
        losses = criterion(net, predictions, targets, masks, num_crowds)
        reduced = {name: value.mean() for name, value in losses.items()}
        total = sum(reduced.values())
        if not torch.isfinite(total) or not all(torch.isfinite(value) for value in reduced.values()):
            raise RuntimeError(f"Non-finite YOLACT loss at iteration {start_iteration + offset}")
        total.backward()
        optimizer.step()
        record = {"iteration": start_iteration + offset + 1, "total_loss": float(total.item()),
                  **{name: float(value.item()) for name, value in reduced.items()}}
        history.append(record)
        print(json.dumps(record), flush=True)
    final_iteration = start_iteration + args.iterations
    training_checkpoint = {
        "model_state": net.state_dict(), "optimizer_state": optimizer.state_dict(),
        "iteration": final_iteration, "config_name": cfg.name,
        "num_classes": cfg.num_classes, "history": history,
        "initial_checkpoint": str(args.initial_checkpoint) if args.initial_checkpoint else None,
    }
    atomic_torch_save(training_checkpoint, args.output_dir / "last_training_checkpoint.pth")
    atomic_torch_save(net.state_dict(), args.output_dir / "model_state.pth")
    summary = {
        "success": True, "dataset_root": str(args.dataset_root), "train_images": len(dataset),
        "config": cfg.name, "num_classes": cfg.num_classes,
        "mouse_category_id": 1, "mouse_foreground_channel": 0,
        "initial_checkpoint": str(args.initial_checkpoint) if args.initial_checkpoint else None,
        "resume_checkpoint": str(args.resume_checkpoint) if args.resume_checkpoint else None,
        "load_result": load_result, "start_iteration": start_iteration,
        "final_iteration": final_iteration, "history": history,
        "device": str(device), "gpu": torch.cuda.get_device_name(device),
        "peak_gpu_memory_bytes": torch.cuda.max_memory_allocated(device),
        "elapsed_seconds": time.time() - started,
        "output_files": ["last_training_checkpoint.pth", "model_state.pth"],
    }
    (args.output_dir / "training_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
