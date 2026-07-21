#!/usr/bin/env python3
"""用真实VisTR checkpoint审计可配置每帧动物数的完整模型契约。"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.train_vistr import register_release_namespaces
from sbea_linux.training.vistr_instances import (
    QUERY_EMBEDDING_KEY,
    configure_instances_per_frame,
    load_task_weights_with_query_resize,
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, default=ROOT)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--target-instances", type=int, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    args = parser.parse_args()
    started = time.time()
    checkpoint = torch.load(args.checkpoint.resolve(), map_location="cpu")
    if "args" not in checkpoint or "model" not in checkpoint:
        raise RuntimeError("VisTR checkpoint must contain args and model")
    tracker_root = args.repo.resolve() / "SBeA_tracker" / "SBeA-Windows-main"
    vistr_root = tracker_root / "SocialBehaviorAtlas" / "train_utils" / "vistr"
    register_release_namespaces(tracker_root, vistr_root)
    from SocialBehaviorAtlas.train_utils.vistr.models import build_model

    model_args = copy.deepcopy(checkpoint["args"])
    model_args.device = "cpu"
    model_args.dataset_file = "ytvos"
    model_args.masks = True
    contract = configure_instances_per_frame(
        model_args, args.target_instances, allow_resize=True
    )
    model, criterion, _ = build_model(model_args)
    load_result = load_task_weights_with_query_resize(model, checkpoint["model"])
    target_state = model.state_dict()
    shared_keys = [
        key
        for key, value in checkpoint["model"].items()
        if key != QUERY_EMBEDDING_KEY
        and key in target_state
        and tuple(value.shape) == tuple(target_state[key].shape)
    ]
    if not shared_keys:
        raise RuntimeError("VisTR variable-instance audit found no shared weight")
    probe_key = shared_keys[len(shared_keys) // 2]
    if not torch.equal(target_state[probe_key], checkpoint["model"][probe_key]):
        raise RuntimeError(f"VisTR shared checkpoint tensor did not transfer exactly: {probe_key}")
    actual_queries = int(model.vistr.num_queries)
    actual_instances = actual_queries // int(model.vistr.num_frames)
    matcher_instances = int(criterion.matcher.num_out)
    if (
        actual_instances != args.target_instances
        or matcher_instances != args.target_instances
        or actual_queries != int(model_args.num_frames) * args.target_instances
    ):
        raise RuntimeError(
            "VisTR full model query/matcher contract mismatch: "
            f"queries={actual_queries}, model_instances={actual_instances}, "
            f"matcher_instances={matcher_instances}"
        )
    report = {
        "success": True,
        "checkpoint": str(args.checkpoint.resolve()),
        "source_instances_per_frame": contract["source_instances_per_frame"],
        "target_instances_per_frame": contract["target_instances_per_frame"],
        "num_frames": contract["num_frames"],
        "num_queries": actual_queries,
        "matcher_num_out": matcher_instances,
        "load_result": load_result,
        "shared_tensor_count": len(shared_keys),
        "exact_shared_probe_key": probe_key,
        "exact_shared_probe_match": True,
        "elapsed_seconds": time.time() - started,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output_json.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, args.output_json)
    print(json.dumps(report, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
