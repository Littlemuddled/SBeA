#!/usr/bin/env python3
"""验证裸权重与训练断点具有相同且可严格加载的模型结构。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from sbea.inference.yolact_checkpoint import load_yolact_state_dict  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference-checkpoint", type=Path, required=True)
    parser.add_argument("--training-checkpoint", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    reference, reference_metadata = load_yolact_state_dict(args.reference_checkpoint)
    trained, trained_metadata = load_yolact_state_dict(args.training_checkpoint)
    if set(reference) != set(trained):
        missing = sorted(set(reference) - set(trained))[:10]
        extra = sorted(set(trained) - set(reference))[:10]
        raise AssertionError(f"YOLACT key mismatch: missing={missing}, extra={extra}")
    shape_mismatches = {
        key: [list(reference[key].shape), list(trained[key].shape)]
        for key in reference
        if reference[key].shape != trained[key].shape
    }
    if shape_mismatches:
        raise AssertionError(f"YOLACT tensor shape mismatch: {shape_mismatches}")
    if reference_metadata["format"] != "bare_state_dict":
        raise AssertionError(reference_metadata)
    if trained_metadata["format"] != "sbea_training_checkpoint":
        raise AssertionError(trained_metadata)
    if trained_metadata["iteration"] is None:
        raise AssertionError("Training checkpoint lost its iteration metadata")
    print(
        json.dumps(
            {
                "success": True,
                "parameter_tensor_count": len(reference),
                "training_iteration": trained_metadata["iteration"],
                "reference_format": reference_metadata["format"],
                "training_format": trained_metadata["format"],
                "all_keys_and_shapes_equal": True,
            }
        )
    )
    del reference, trained
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
