#!/usr/bin/env python3
"""GPU training wrapper for a Linux DeepLabCut 2.2 SBeA pose project."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import yaml


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--initial-checkpoint-prefix", type=Path)
    parser.add_argument("--resume-checkpoint-prefix", type=Path)
    parser.add_argument("--shuffle", type=int, default=1)
    parser.add_argument("--training-set-index", type=int, default=0)
    parser.add_argument("--max-iterations", type=int, default=1)
    parser.add_argument("--display-iterations", type=int, default=1)
    parser.add_argument("--save-iterations", type=int, default=1)
    parser.add_argument("--gpu", type=int, default=0)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.initial_checkpoint_prefix and args.resume_checkpoint_prefix:
        raise ValueError("Specify at most one initial or resume checkpoint")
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
    checkpoint = args.resume_checkpoint_prefix or args.initial_checkpoint_prefix
    if checkpoint:
        checkpoint = checkpoint.resolve()
        if not Path(str(checkpoint) + ".index").is_file():
            raise FileNotFoundError(f"Missing TensorFlow checkpoint index: {checkpoint}.index")
        payload = yaml.safe_load(pose_config.read_text(encoding="utf-8"))
        payload["init_weights"] = str(checkpoint)
        pose_config.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")

    started = time.time()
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
    snapshots = sorted(pose_config.parent.glob("snapshot-*.index"))
    if not snapshots:
        raise RuntimeError("DeepLabCut returned without writing a snapshot")
    prefixes = [str(path)[: -len(".index")] for path in snapshots]
    summary = {
        "config": str(config),
        "pose_config": str(pose_config),
        "initial_checkpoint": str(checkpoint) if checkpoint else None,
        "checkpoint_mode": "resume" if args.resume_checkpoint_prefix else "initial",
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
