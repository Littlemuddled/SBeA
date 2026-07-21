#!/usr/bin/env python3
"""VisTR增量训练曲线的纯CPU回归测试。"""

from __future__ import annotations

import tempfile
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from training.common.vistr_visualization import write_vistr_training_curve


def main() -> int:
    history = [
        {
            "epoch": index,
            "lr": 1e-4 if index < 2 else 1e-5,
            "loss": 30.0 / (index + 1),
            "loss_bbox": 2.0 / (index + 1),
            "loss_giou": 3.0 / (index + 1),
            "loss_mask": 0.5 / (index + 1),
            "loss_dice": 0.8 / (index + 1),
        }
        for index in range(3)
    ]
    with tempfile.TemporaryDirectory() as temporary:
        output = Path(temporary) / "training_curve.png"
        write_vistr_training_curve(history[:1], output)
        first = cv2.imread(str(output))
        assert first is not None and first.shape[0] > 100
        write_vistr_training_curve(history, output)
        complete = cv2.imread(str(output))
        assert complete is not None and complete.shape == first.shape
    print("vistr_training_visualization_test=passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
