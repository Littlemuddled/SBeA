#!/usr/bin/env python3
"""用目标环境真实EfficientNet-B4验证特征蒸馏前向与原forward等价。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
from efficientnet_pytorch import EfficientNet

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from training.reid.train import _forward_with_pooled_features


def main() -> int:
    torch.manual_seed(20260720)
    model = EfficientNet.from_name("efficientnet-b4", num_classes=10).eval()
    # 使用正式224输入和batch=2，覆盖真实训练形状；测试留在CPU，不争用长训GPU。
    images = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        reference = model(images)
        logits, features = _forward_with_pooled_features(model, images)
    maximum_difference = float(torch.max(torch.abs(reference - logits)))
    if tuple(logits.shape) != (2, 10) or tuple(features.shape) != (2, 1792):
        raise AssertionError(
            f"Unexpected EfficientNet outputs: {logits.shape}, {features.shape}"
        )
    if maximum_difference != 0.0:
        raise AssertionError(
            f"Feature forward changed EfficientNet logits: {maximum_difference}"
        )
    if not torch.isfinite(features).all():
        raise AssertionError("EfficientNet pooled features contain NaN or Inf")
    print(
        json.dumps(
            {
                "success": True,
                "model": "efficientnet-b4",
                "input_shape": list(images.shape),
                "logits_shape": list(logits.shape),
                "features_shape": list(features.shape),
                "maximum_logit_difference": maximum_difference,
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
