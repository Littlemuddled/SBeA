#!/usr/bin/env python3
"""实际加载EfficientNet-B4 ImageNet骨干并验证10类身份头没有被1000类权重覆盖。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from efficientnet_pytorch import EfficientNet
from efficientnet_pytorch.utils import load_pretrained_weights


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    args = parser.parse_args()
    if not args.checkpoint.is_file() or args.checkpoint.stat().st_size < 1_000_000:
        raise RuntimeError(f"ImageNet checkpoint missing or too small: {args.checkpoint}")
    payload = torch.load(args.checkpoint, map_location="cpu")
    if tuple(payload["_fc.weight"].shape) != (1000, 1792):
        raise RuntimeError("EfficientNet-B4 source classifier shape is not 1000x1792")
    model = EfficientNet.from_name("efficientnet-b4", num_classes=10)
    head_before = model._fc.weight.detach().clone()
    load_pretrained_weights(
        model, "efficientnet-b4", weights_path=str(args.checkpoint),
        load_fc=False, verbose=False,
    )
    if tuple(model._fc.weight.shape) != (10, 1792):
        raise RuntimeError("Identity classifier shape changed while loading backbone")
    if not torch.equal(head_before, model._fc.weight.detach()):
        raise RuntimeError("Identity classifier was overwritten by ImageNet fc")
    stem = model._conv_stem.weight.detach()
    source_stem = payload["_conv_stem.weight"]
    if not torch.equal(stem, source_stem):
        raise RuntimeError("EfficientNet backbone stem did not load exactly")
    summary = {
        "success": True,
        "checkpoint": str(args.checkpoint.resolve()),
        "source_classifier_shape": list(payload["_fc.weight"].shape),
        "identity_classifier_shape": list(model._fc.weight.shape),
        "identity_head_unchanged_from_random_initialization": True,
        "backbone_stem_exact_match": True,
    }
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
