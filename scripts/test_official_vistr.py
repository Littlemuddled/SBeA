#!/usr/bin/env python3
"""Build official VisTR from its saved args, load weights strictly, and run GPU inference."""

from __future__ import annotations

import argparse
import json
import os
import sys
import types
from pathlib import Path

import torch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--height", type=int, default=128)
    parser.add_argument("--width", type=int, default=160)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    tracker_root = args.repo / "SBeA_tracker" / "SBeA-Windows-main"
    vistr_root = tracker_root / "SocialBehaviorAtlas" / "train_utils" / "vistr"
    sys.path.insert(0, str(tracker_root))
    sys.path.insert(0, str(vistr_root))

    # The release's SocialBehaviorAtlas/__init__.py eagerly imports Windows-only
    # .pyd modules. Register namespace shells so the released pure-Python VisTR
    # sources can resolve their absolute imports without executing that GUI API.
    namespace_paths = {
        "SocialBehaviorAtlas": tracker_root / "SocialBehaviorAtlas",
        "SocialBehaviorAtlas.train_utils": tracker_root / "SocialBehaviorAtlas" / "train_utils",
        "SocialBehaviorAtlas.train_utils.vistr": vistr_root,
    }
    for module_name, module_path in namespace_paths.items():
        module = types.ModuleType(module_name)
        module.__path__ = [str(module_path)]
        sys.modules[module_name] = module

    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    saved_args = checkpoint["args"]
    # Model construction uses the checkpoint's exact training hyperparameters.
    saved_args.device = args.device
    from models import build_model

    model, _, _ = build_model(saved_args)
    load_result = model.load_state_dict(checkpoint["model"], strict=True)
    device = torch.device(args.device)
    model.to(device).eval()
    frames = [
        torch.rand(3, args.height, args.width, device=device)
        for _ in range(saved_args.num_frames)
    ]
    torch.cuda.reset_peak_memory_stats(device)
    with torch.no_grad():
        output = model(frames)
    tensor_summary = {
        key: {
            "shape": list(value.shape),
            "dtype": str(value.dtype),
            "finite": bool(torch.isfinite(value).all()),
        }
        for key, value in output.items()
        if torch.is_tensor(value)
    }
    result = {
        "checkpoint": str(args.checkpoint),
        "checkpoint_epoch": checkpoint.get("epoch"),
        "load_result": str(load_result),
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device),
        "input_frames": saved_args.num_frames,
        "input_size": [args.height, args.width],
        "num_queries": saved_args.num_queries,
        "num_classes": saved_args.num_classes,
        "hidden_dim": saved_args.hidden_dim,
        "outputs": tensor_summary,
        "peak_gpu_memory_bytes": torch.cuda.max_memory_allocated(device),
        "torch_home": os.environ.get("TORCH_HOME"),
    }
    if not tensor_summary or not all(value["finite"] for value in tensor_summary.values()):
        raise RuntimeError(f"Invalid VisTR output: {result}")
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
