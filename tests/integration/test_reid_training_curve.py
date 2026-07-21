#!/usr/bin/env python3
"""ReID逐epoch训练曲线的非空、可解码回归。"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from training.reid.train import plot_training_history


def main() -> int:
    history = [
        {
            "epoch": epoch,
            "train_loss": 1.0 / (epoch + 1),
            "val_loss": 1.2 / (epoch + 1),
            "train_accuracy": 0.5 + epoch * 0.1,
            "val_accuracy": 0.4 + epoch * 0.1,
        }
        for epoch in range(3)
    ]
    with tempfile.TemporaryDirectory(prefix="sbea-reid-curve-") as directory:
        output = Path(directory) / "curve.png"
        plot_training_history(history, output)
        if not output.is_file() or output.stat().st_size == 0:
            raise RuntimeError("ReID training curve was not created")
        with Image.open(output) as image:
            image.load()
            if image.width < 100 or image.height < 100:
                raise RuntimeError(f"ReID training curve is unexpectedly small: {image.size}")
    print("REID_TRAINING_CURVE_TEST_OK epochs=3 decoded=1")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
