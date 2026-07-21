#!/usr/bin/env python3
"""GPU training wrapper for a Linux DeepLabCut 2.2 SBeA pose project."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from pathlib import Path

import yaml

from sbea_linux.training.dlc_checkpoint import (
    checkpoint_files,
    checkpoint_provenance,
    sorted_snapshot_prefixes,
)
from sbea_linux.training.dlc_schedule import (
    resume_relative_multi_step,
    snapshot_iteration,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--initial-checkpoint-prefix", type=Path)
    parser.add_argument("--resume-checkpoint-prefix", type=Path)
    parser.add_argument(
        "--default-backbone-initialization",
        action="store_true",
        help="使用 DLC 创建训练集时写入 pose_cfg 的标准骨干初值，不加载任务快照",
    )
    parser.add_argument("--shuffle", type=int, default=1)
    parser.add_argument("--training-set-index", type=int, default=0)
    parser.add_argument("--max-iterations", type=int, default=1)
    parser.add_argument("--display-iterations", type=int, default=1)
    parser.add_argument("--save-iterations", type=int, default=1)
    parser.add_argument("--gpu", type=int, default=0)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    selected_modes = sum(
        map(
            bool,
            (
                args.initial_checkpoint_prefix,
                args.resume_checkpoint_prefix,
                args.default_backbone_initialization,
            ),
        )
    )
    if selected_modes != 1:
        raise ValueError(
            "Specify exactly one initial checkpoint, resume checkpoint, or "
            "default-backbone-initialization"
        )
    if min(args.max_iterations, args.display_iterations, args.save_iterations) < 1:
        raise ValueError("Iteration arguments must be positive")
    import tensorflow as tf
    import deeplabcut

    gpus = tf.config.list_physical_devices("GPU")
    if args.gpu >= len(gpus):
        raise RuntimeError(f"Requested GPU {args.gpu}, available devices: {gpus}")
    config = args.config.resolve()
    if not config.is_file():
        raise FileNotFoundError(config)
    project_root = config.parent
    pose_configs = list(project_root.glob("dlc-models/iteration-*/**/train/pose_cfg.yaml"))
    if len(pose_configs) != 1:
        raise RuntimeError(f"Expected exactly one train pose_cfg.yaml, found {pose_configs}")
    pose_config = pose_configs[0]
    # 上一次进程若在临时改写pose_cfg后被强制中断，先恢复精确备份，并保留中断态
    # 文件用于取证。正常退出时备份会在finally中原子移回原路径。
    pose_backup = pose_config.with_name(pose_config.name + ".sbea-resume-backup")
    interrupted_recovery = None
    if pose_backup.is_file():
        interrupted_recovery = pose_config.with_name(
            pose_config.name + f".interrupted-{int(time.time())}"
        )
        shutil.copy2(pose_config, interrupted_recovery)
        os.replace(pose_backup, pose_config)
    original_pose_text = pose_config.read_text(encoding="utf-8")
    original_pose_payload = yaml.safe_load(original_pose_text)
    original_init_weights = original_pose_payload.get("init_weights")
    checkpoint = args.resume_checkpoint_prefix or args.initial_checkpoint_prefix
    schedule_provenance = {
        "scheduler_semantics": "deeplabcut_2_2_absolute_iteration_from_initialization",
        "resume_iteration": None,
        "original_multi_step": original_pose_payload.get("multi_step"),
        "effective_relative_multi_step": original_pose_payload.get("multi_step"),
        "effective_absolute_multi_step": original_pose_payload.get("multi_step"),
    }
    pose_temporarily_modified = False
    if checkpoint:
        checkpoint = checkpoint.resolve()
        checkpoint_files(checkpoint)
        payload = yaml.safe_load(original_pose_text)
        payload["init_weights"] = str(checkpoint)
        if args.resume_checkpoint_prefix:
            adjusted, schedule_provenance = resume_relative_multi_step(
                payload.get("multi_step"),
                resume_iteration=snapshot_iteration(checkpoint),
                requested_max_iteration=args.max_iterations,
            )
            payload["multi_step"] = adjusted
        backup_temporary = pose_backup.with_name(pose_backup.name + ".tmp")
        backup_temporary.write_text(original_pose_text, encoding="utf-8")
        os.replace(backup_temporary, pose_backup)
        temporary_pose = pose_config.with_name(pose_config.name + ".sbea-write-tmp")
        temporary_pose.write_text(
            yaml.safe_dump(payload, sort_keys=False), encoding="utf-8"
        )
        os.replace(temporary_pose, pose_config)
        pose_temporarily_modified = True
        initialization_provenance = checkpoint_provenance(checkpoint)
    else:
        if not original_init_weights:
            raise RuntimeError(f"DLC pose config has no init_weights: {pose_config}")
        default_checkpoint = Path(str(original_init_weights)).resolve()
        # DLC 2.2自带的ResNet-50是TensorFlow v1单文件；这里既验证文件，也记录哈希。
        checkpoint_files(default_checkpoint)
        initialization_provenance = checkpoint_provenance(default_checkpoint)

    started = time.time()
    try:
        deeplabcut.train_network(
            str(config),
            shuffle=args.shuffle,
            trainingsetindex=args.training_set_index,
            displayiters=args.display_iterations,
            saveiters=args.save_iterations,
            maxiters=args.max_iterations,
            allow_growth=True,
            gputouse=args.gpu,
            keepdeconvweights=True,
        )
    finally:
        if pose_temporarily_modified and pose_backup.is_file():
            os.replace(pose_backup, pose_config)
    snapshot_indices = list(pose_config.parent.glob("snapshot-*.index"))
    if not snapshot_indices:
        raise RuntimeError("DeepLabCut returned without writing a snapshot")
    prefixes = [str(path) for path in sorted_snapshot_prefixes(snapshot_indices)]
    summary = {
        "config": str(config),
        "pose_config": str(pose_config),
        "initial_checkpoint": str(checkpoint) if checkpoint else None,
        "checkpoint_mode": (
            "resume"
            if args.resume_checkpoint_prefix
            else "task_checkpoint"
            if args.initial_checkpoint_prefix
            else "default_backbone"
        ),
        "default_backbone_init_weights": (
            str(original_init_weights)
            if args.default_backbone_initialization
            else None
        ),
        "initialization_provenance": initialization_provenance,
        "learning_rate_schedule": schedule_provenance,
        "interrupted_pose_config_recovery": (
            str(interrupted_recovery) if interrupted_recovery else None
        ),
        "max_iterations": args.max_iterations,
        "gpu_index": args.gpu,
        "gpu_devices": [device.name for device in gpus],
        "snapshots": prefixes,
        "latest_snapshot": prefixes[-1],
        "elapsed_seconds": time.time() - started,
        "success": True,
    }
    (project_root / "sbea_dlc_training_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
