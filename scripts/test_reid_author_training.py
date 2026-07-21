#!/usr/bin/env python3
"""作者ReID训练曲线审计器的合成回归测试。"""

from __future__ import annotations

import csv
import tempfile
from pathlib import Path

from sbea_linux.evaluation.reid_author_training import audit_author_reid_training


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="sbea-author-reid-") as directory:
        root = Path(directory).resolve()
        curve = root / "curve.csv"
        fields = [
            "epoch", "epoch_mins", "train_loss", "train_acc_1", "train_acc_5",
            "valid_loss", "valid_acc_1", "valid_acc_5",
        ]
        with curve.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            for epoch, train_correct, valid_correct in ((0, 1, 1), (1, 3, 3)):
                writer.writerow(
                    {
                        "epoch": epoch, "epoch_mins": 1, "train_loss": 1 / (epoch + 1),
                        "train_acc_1": train_correct / 100, "train_acc_5": 1,
                        "valid_loss": 1 / (epoch + 1), "valid_acc_1": valid_correct / 20,
                        "valid_acc_5": 1,
                    }
                )
        manifest = root / "manifest.csv"
        with manifest.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["path", "label", "split"])
            writer.writeheader()
            writer.writerows(
                [
                    {"path": "/tmp/a", "label": "A1", "split": "train"},
                    {"path": "/tmp/b", "label": "A2", "split": "val"},
                ]
            )
        report = audit_author_reid_training(
            experiments={"synthetic": curve},
            public_manifests={"synthetic": manifest},
            output_dir=root / "output",
            expected_epochs=2,
            expected_train_images=100,
            expected_valid_images=20,
        )
        assert report["records"][0]["author_train_images_per_epoch"] == 100
        assert report["records"][0]["author_valid_images_per_epoch"] == 20
        assert Path(report["output_files"][0]).is_file()
    print("REID_AUTHOR_TRAINING_TEST_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
