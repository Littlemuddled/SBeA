#!/usr/bin/env python3
"""在真实SBeA VisTR模型上审计官方COCO初始化，并输出可视化。"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import matplotlib
import torch

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402

from scripts.train_vistr import register_release_namespaces
from sbea_linux.training.vistr_initialization import apply_coco_pretrained_weights


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--architecture-checkpoint", type=Path, required=True)
    parser.add_argument("--coco-pretrained-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    tracker = args.repo / "SBeA_tracker" / "SBeA-Windows-main"
    vistr_root = tracker / "SocialBehaviorAtlas" / "train_utils" / "vistr"
    register_release_namespaces(tracker, vistr_root)
    from SocialBehaviorAtlas.train_utils.vistr.models import build_model

    architecture = torch.load(args.architecture_checkpoint, map_location="cpu")
    if "args" not in architecture:
        raise RuntimeError("Architecture checkpoint has no args")
    model_args = copy.deepcopy(architecture["args"])
    model_args.device = "cpu"
    model, _, _ = build_model(model_args)
    result = apply_coco_pretrained_weights(model, args.coco_pretrained_checkpoint)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    values = [
        result["source_tensor_count"],
        result["exact_loaded_tensor_count"],
        result["reset_head_count"],
        len(result["ignored_source_keys"]),
        len(result["random_target_keys"]),
    ]
    labels = ["COCO source", "Loaded exact", "Reset heads", "Ignored old", "Random SBeA"]
    figure, axis = plt.subplots(figsize=(10, 5), constrained_layout=True)
    axis.bar(labels, values, color=["#4c78a8", "#59a14f", "#f28e2b", "#e15759", "#b07aa1"])
    axis.set_ylabel("Tensor count")
    axis.set_title("VisTR COCO to SBeA initialization contract")
    axis.grid(axis="y", alpha=0.25)
    for index, value in enumerate(values):
        axis.text(index, value + 5, str(value), ha="center")
    plot = args.output_dir / "vistr_coco_initialization_contract.png"
    figure.savefig(plot, dpi=180)
    plt.close(figure)
    summary = {
        "success": True,
        "architecture_checkpoint": str(args.architecture_checkpoint.resolve()),
        "architecture_epoch": architecture.get("epoch"),
        "initialization": result,
        "output_files": [plot.name],
    }
    report = args.output_dir / "vistr_coco_initialization_contract.json"
    report.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

