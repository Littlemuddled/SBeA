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
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from sbea_linux.training.yolact_schedule import scheduled_learning_rate


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, default=ROOT)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--train-image-root", type=Path)
    parser.add_argument("--valid-image-root", type=Path)
    parser.add_argument("--train-annotation", type=Path)
    parser.add_argument("--valid-annotation", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--initial-checkpoint", type=Path)
    parser.add_argument("--resume-checkpoint", type=Path)
    parser.add_argument(
        "--random-initialization",
        action="store_true",
        help="不加载任务权重，从新建 YOLACT++ 模型开始训练",
    )
    parser.add_argument(
        "--backbone-checkpoint",
        type=Path,
        help="可选 ImageNet ResNet-50 骨干；只可与 --random-initialization 同用",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--iterations", type=int, default=1,
        help="目标总迭代数；恢复训练时不会在已有迭代数上重复追加",
    )
    parser.add_argument("--save-interval", type=int, default=1000)
    parser.add_argument("--print-interval", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument(
        "--lr-warmup-until",
        type=int,
        help="线性warmup的最后一个全局iteration；默认读取官方cfg（500）",
    )
    parser.add_argument(
        "--lr-warmup-init",
        type=float,
        help="warmup初始学习率；默认读取官方cfg（1e-4）",
    )
    parser.add_argument(
        "--learning-rate-steps",
        help="逗号分隔的全局iteration；默认读取官方cfg",
    )
    parser.add_argument(
        "--learning-rate-gamma",
        type=float,
        help="每过一个step的学习率倍数；默认读取官方cfg（0.1）",
    )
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
    selected_modes = sum(
        map(bool, (args.initial_checkpoint, args.resume_checkpoint, args.random_initialization))
    )
    if selected_modes != 1:
        raise ValueError(
            "Specify exactly one of initial-checkpoint, resume-checkpoint, "
            "or random-initialization"
        )
    if args.backbone_checkpoint and not args.random_initialization:
        raise ValueError("backbone-checkpoint requires random-initialization")
    if args.backbone_checkpoint and not args.backbone_checkpoint.is_file():
        raise FileNotFoundError(args.backbone_checkpoint)
    if (
        args.iterations < 1
        or args.save_interval < 1
        or args.print_interval < 1
        or args.batch_size < 1
        or args.workers < 0
    ):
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

    warmup_until = (
        int(args.lr_warmup_until)
        if args.lr_warmup_until is not None
        else int(cfg.lr_warmup_until)
    )
    warmup_initial_learning_rate = (
        float(args.lr_warmup_init)
        if args.lr_warmup_init is not None
        else float(cfg.lr_warmup_init)
    )
    learning_rate_steps = (
        tuple(int(value.strip()) for value in args.learning_rate_steps.split(",") if value.strip())
        if args.learning_rate_steps is not None
        else tuple(map(int, cfg.lr_steps))
    )
    learning_rate_gamma = (
        float(args.learning_rate_gamma)
        if args.learning_rate_gamma is not None
        else float(cfg.gamma)
    )
    # 在启动长任务前就验证完整调度参数，不能训练数小时后才发现格式错误。
    scheduled_learning_rate(
        iteration=0,
        base_learning_rate=args.learning_rate,
        warmup_initial_learning_rate=warmup_initial_learning_rate,
        warmup_until=warmup_until,
        learning_rate_steps=learning_rate_steps,
        gamma=learning_rate_gamma,
    )

    simple_image_root = args.dataset_root / "images"
    train_image_root = args.train_image_root or (
        simple_image_root
        if simple_image_root.is_dir()
        else args.dataset_root / "train" / "JPEGImages"
    )
    valid_image_root = args.valid_image_root or (
        simple_image_root
        if simple_image_root.is_dir()
        else args.dataset_root / "valid" / "JPEGImages"
    )
    standard_annotations = args.dataset_root / "annotations"
    coco_annotations = args.dataset_root / "coco_annotations"
    train_info = args.train_annotation or (
        standard_annotations / "instances_train.json"
        if (standard_annotations / "instances_train.json").is_file()
        else coco_annotations / "instances_train.json"
    )
    valid_info = args.valid_annotation or (
        standard_annotations / "instances_valid.json"
        if (standard_annotations / "instances_valid.json").is_file()
        else coco_annotations / "instances_valid.json"
    )
    required_paths = (train_image_root, valid_image_root, train_info, valid_info)
    if not all(path.is_dir() if index < 2 else path.is_file()
               for index, path in enumerate(required_paths)):
        raise RuntimeError(f"Incomplete YOLACT dataset paths: {required_paths}")
    cfg.dataset = Config({
        "name": "SBeA COCO instance dataset", "train_images": str(train_image_root),
        "train_info": str(train_info), "valid_images": str(valid_image_root),
        "valid_info": str(valid_info),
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
        image_path=str(train_image_root), info_file=str(train_info),
        transform=SSDAugmentation(MEANS)
    )
    if len(dataset) < args.batch_size:
        raise RuntimeError(f"YOLACT train images {len(dataset)} < batch size {args.batch_size}")
    generator = torch.Generator().manual_seed(args.random_seed)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True,
                        num_workers=args.workers, collate_fn=detection_collate,
                        pin_memory=True, generator=generator, drop_last=True)
    net = Yolact()
    start_iteration = 0
    load_result = None
    initialization_mode = "random_all_parameters"
    root_initialization_mode = initialization_mode
    if args.initial_checkpoint:
        state = torch.load(args.initial_checkpoint, map_location="cpu")
        load_result = str(net.load_state_dict(state, strict=True))
        initialization_mode = "task_checkpoint"
        root_initialization_mode = initialization_mode
    elif args.resume_checkpoint:
        payload = torch.load(args.resume_checkpoint, map_location="cpu")
        if payload.get("config_name") != cfg.name or payload.get("num_classes") != cfg.num_classes:
            raise RuntimeError("YOLACT resume checkpoint configuration differs")
        load_result = str(net.load_state_dict(payload["model_state"], strict=True))
        start_iteration = int(payload["iteration"])
        initialization_mode = "resume_checkpoint"
        root_initialization_mode = str(
            payload.get(
                "root_initialization_mode",
                payload.get("initialization_mode", "unknown_before_resume"),
            )
        )
    elif args.backbone_checkpoint:
        # 这是官方 train.py 的任务级从头训练路径：骨干来自通用 ImageNet，
        # 检测、掩码和原型分支由 YOLACT++ 自己初始化，不加载 SBeA 任务权重。
        net.init_weights(str(args.backbone_checkpoint))
        load_result = "task_weights_skipped; official init_weights loaded backbone only"
        initialization_mode = "imagenet_backbone_only"
        root_initialization_mode = initialization_mode
    else:
        load_result = "task_weights_skipped; all parameters use constructor initialization"
    net = net.to(device)
    net.train()
    optimizer = torch.optim.SGD(net.parameters(), lr=args.learning_rate,
                                momentum=args.momentum, weight_decay=args.weight_decay)
    history = []
    if args.resume_checkpoint:
        optimizer.load_state_dict(payload["optimizer_state"])
        history = list(payload.get("history", []))
    criterion = MultiBoxLoss(
        num_classes=cfg.num_classes, pos_threshold=cfg.positive_iou_threshold,
        neg_threshold=cfg.negative_iou_threshold, negpos_ratio=cfg.ohem_negpos_ratio,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    iterator = iter(loader)
    torch.cuda.reset_peak_memory_stats(device)
    started = time.time()
    if start_iteration >= args.iterations:
        raise RuntimeError(
            f"Resume iteration {start_iteration} already reached target {args.iterations}"
        )

    def checkpoint_payload(iteration: int) -> dict[str, object]:
        return {
            "model_state": net.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "iteration": iteration,
            "config_name": cfg.name,
            "num_classes": cfg.num_classes,
            "history": history,
            "initial_checkpoint": (
                str(args.initial_checkpoint) if args.initial_checkpoint else None
            ),
            "initialization_mode": initialization_mode,
            "root_initialization_mode": root_initialization_mode,
            "backbone_checkpoint": (
                str(args.backbone_checkpoint) if args.backbone_checkpoint else None
            ),
            "learning_rate_schedule": {
                "base": args.learning_rate,
                "warmup_initial": warmup_initial_learning_rate,
                "warmup_until": warmup_until,
                "steps": list(learning_rate_steps),
                "gamma": learning_rate_gamma,
            },
        }

    for iteration_index in range(start_iteration, args.iterations):
        current_learning_rate = scheduled_learning_rate(
            iteration=iteration_index,
            base_learning_rate=args.learning_rate,
            warmup_initial_learning_rate=warmup_initial_learning_rate,
            warmup_until=warmup_until,
            learning_rate_steps=learning_rate_steps,
            gamma=learning_rate_gamma,
        )
        for parameter_group in optimizer.param_groups:
            parameter_group["lr"] = current_learning_rate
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
            raise RuntimeError(f"Non-finite YOLACT loss at iteration {iteration_index + 1}")
        total.backward()
        optimizer.step()
        record = {"iteration": iteration_index + 1,
                  "learning_rate": current_learning_rate,
                  "total_loss": float(total.item()),
                  **{name: float(value.item()) for name, value in reduced.items()}}
        history.append(record)
        if (
            iteration_index == start_iteration
            or (iteration_index + 1) % args.print_interval == 0
            or iteration_index + 1 == args.iterations
        ):
            print(json.dumps(record), flush=True)
        if (iteration_index + 1) % args.save_interval == 0:
            saved_payload = checkpoint_payload(iteration_index + 1)
            atomic_torch_save(saved_payload, args.output_dir / "last_training_checkpoint.pth")
            # 不再像旧迁移入口那样覆盖唯一中间断点。长预算可在10k/20k/...逐点
            # 独立评价并选择valid最佳模型，且所有大文件仍位于NAS输出目录。
            atomic_torch_save(
                saved_payload,
                args.output_dir / f"checkpoint_iteration_{iteration_index + 1:07d}.pth",
            )
    final_iteration = args.iterations
    training_checkpoint = checkpoint_payload(final_iteration)
    atomic_torch_save(training_checkpoint, args.output_dir / "last_training_checkpoint.pth")
    atomic_torch_save(net.state_dict(), args.output_dir / "model_state.pth")
    summary = {
        "success": True, "dataset_root": str(args.dataset_root), "train_images": len(dataset),
        "train_image_root": str(train_image_root),
        "valid_image_root": str(valid_image_root),
        "train_annotation": str(train_info), "valid_annotation": str(valid_info),
        "config": cfg.name, "num_classes": cfg.num_classes,
        "mouse_category_id": 1, "mouse_foreground_channel": 0,
        "initial_checkpoint": str(args.initial_checkpoint) if args.initial_checkpoint else None,
        "resume_checkpoint": str(args.resume_checkpoint) if args.resume_checkpoint else None,
        "initialization_mode": initialization_mode,
        "root_initialization_mode": root_initialization_mode,
        "backbone_checkpoint": str(args.backbone_checkpoint) if args.backbone_checkpoint else None,
        "load_result": load_result, "start_iteration": start_iteration,
        "final_iteration": final_iteration, "history": history,
        "learning_rate_schedule": {
            "base": args.learning_rate,
            "warmup_initial": warmup_initial_learning_rate,
            "warmup_until": warmup_until,
            "steps": list(learning_rate_steps),
            "gamma": learning_rate_gamma,
        },
        "save_interval": args.save_interval, "print_interval": args.print_interval,
        "device": str(device), "gpu": torch.cuda.get_device_name(device),
        "peak_gpu_memory_bytes": torch.cuda.max_memory_allocated(device),
        "elapsed_seconds": time.time() - started,
        "output_files": [
            "last_training_checkpoint.pth",
            "model_state.pth",
            *[
                path.name
                for path in sorted(args.output_dir.glob("checkpoint_iteration_*.pth"))
            ],
        ],
    }
    (args.output_dir / "training_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
