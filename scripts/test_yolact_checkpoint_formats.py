#!/usr/bin/env python3
"""验证作者裸权重与Python训练断点具有相同且可严格加载的模型结构。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sbea_linux.inference.yolact_checkpoint import load_yolact_state_dict  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--author-checkpoint", type=Path, required=True)
    parser.add_argument("--training-checkpoint", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    author, author_metadata = load_yolact_state_dict(args.author_checkpoint)
    trained, trained_metadata = load_yolact_state_dict(args.training_checkpoint)
    if set(author) != set(trained):
        missing = sorted(set(author) - set(trained))[:10]
        extra = sorted(set(trained) - set(author))[:10]
        raise AssertionError(f"YOLACT key mismatch: missing={missing}, extra={extra}")
    shape_mismatches = {
        key: [list(author[key].shape), list(trained[key].shape)]
        for key in author
        if author[key].shape != trained[key].shape
    }
    if shape_mismatches:
        raise AssertionError(f"YOLACT tensor shape mismatch: {shape_mismatches}")
    if author_metadata["format"] != "author_bare_state_dict":
        raise AssertionError(author_metadata)
    if trained_metadata["format"] != "sbea_training_checkpoint":
        raise AssertionError(trained_metadata)
    if trained_metadata["iteration"] is None:
        raise AssertionError("Training checkpoint lost its iteration metadata")
    print(
        json.dumps(
            {
                "success": True,
                "parameter_tensor_count": len(author),
                "training_iteration": trained_metadata["iteration"],
                "author_format": author_metadata["format"],
                "training_format": trained_metadata["format"],
                "all_keys_and_shapes_equal": True,
            }
        )
    )
    del author, trained
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
