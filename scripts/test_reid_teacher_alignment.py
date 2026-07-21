#!/usr/bin/env python3
"""ReID教师缓存对齐审计的正例和指纹负例回归。"""

from __future__ import annotations

import hashlib
import tempfile
from pathlib import Path

import cv2
import torch

from sbea_linux.evaluation.reid_teacher_alignment import (
    analyze_reid_teacher_alignment,
)


def main() -> int:
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        manual = root / "manual"
        pseudo = root / "pseudo"
        manual.mkdir()
        pseudo.mkdir()
        paths = [manual / "a.jpg", manual / "b.jpg", pseudo / "c.jpg"]
        for path in paths:
            path.write_bytes(b"not-decoded-by-this-audit")
        manifest = root / "manifest.csv"
        manifest.write_text(
            "path,label,split\n"
            f"{paths[0]},A1,train\n"
            f"{paths[1]},A2,train\n"
            f"{paths[2]},A1,train\n"
            f"{manual / 'valid-a.jpg'},A1,val\n"
            f"{manual / 'valid-b.jpg'},A2,val\n",
            encoding="utf-8",
        )
        classes = ["A1", "A2"]
        contract = {
            "manifest_fingerprint": {
                "sha256": hashlib.sha256(manifest.read_bytes()).hexdigest()
            },
            "class_names": classes,
            "transform": "synthetic",
        }
        cache = root / "cache.pt"
        torch.save(
            {
                "contract": contract,
                "logits": torch.tensor([[5.0, 0.0], [4.0, 1.0], [3.0, 0.0]]),
            },
            cache,
        )
        output = root / "output"
        report = analyze_reid_teacher_alignment(
            manifest=manifest,
            cache=cache,
            output_dir=output,
            group_roots={"manual": manual, "pseudo": pseudo},
        )
        assert report["train_row_count"] == 3
        assert report["metrics"]["overall"]["top1_accuracy"] == 2 / 3
        assert report["metrics"]["manual"]["mismatch_count"] == 1
        assert report["metrics"]["pseudo"]["top1_accuracy"] == 1.0
        image = cv2.imread(str(output / "teacher_alignment_dashboard.png"))
        assert image is not None and image.size > 0 and float(image.std()) > 1e-3

        # 修改manifest后必须拒绝旧缓存，证明行号相同但内容变化不会静默错配。
        manifest.write_text(manifest.read_text() + f"{pseudo / 'd.jpg'},A2,train\n")
        try:
            analyze_reid_teacher_alignment(
                manifest=manifest,
                cache=cache,
                output_dir=root / "changed",
                group_roots={"manual": manual, "pseudo": pseudo},
            )
        except RuntimeError as error:
            assert "指纹" in str(error)
        else:
            raise AssertionError("内容变化的manifest必须被教师缓存审计拒绝")
    print("REID_TEACHER_ALIGNMENT_TEST_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
