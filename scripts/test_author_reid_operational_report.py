#!/usr/bin/env python3
"""回归作者ReID operational报告的逐张量门禁和语义声明。"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sbea_linux.evaluation.reid_operational import (  # noqa: E402
    build_author_reid_operational_report,
)


def _image(path: Path, offset: int) -> None:
    image = np.zeros((96, 128, 3), dtype=np.uint8)
    image[:, :, 0] = np.arange(128, dtype=np.uint8)[None, :]
    image[:, :, 1] = np.arange(96, dtype=np.uint8)[:, None]
    image[:, :, 2] = offset
    assert cv2.imwrite(str(path), image)


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="sbea-author-reid-") as directory:
        root = Path(directory).resolve()
        source = root / "author.pt"
        deployment = root / "deployment.pt"
        state = {
            "stem.weight": torch.arange(12, dtype=torch.float32).reshape(3, 4),
            "_fc.weight": torch.arange(20, dtype=torch.float32).reshape(2, 10),
            "_fc.bias": torch.tensor([0.25, -0.25]),
        }
        torch.save(state, source)
        torch.save({"state_dict": state}, deployment)
        confusion = root / "confusion.png"
        samples = root / "samples.jpg"
        _image(confusion, 80)
        _image(samples, 160)
        evaluation = root / "evaluation_summary.json"
        evaluation.write_text(
            json.dumps(
                {
                    "success": True,
                    "checkpoint": str(deployment),
                    "split": "val",
                    "class_names": ["A1", "A2"],
                    "macro_top1_accuracy": 0.95,
                    "output_files": [confusion.name, samples.name],
                }
            ),
            encoding="utf-8",
        )
        report = build_author_reid_operational_report(
            source_checkpoint=source,
            deployment_checkpoint=deployment,
            evaluation_summary=evaluation,
            output_dir=root / "report",
            minimum_macro_top1=0.9,
            expected_class_names=["A1", "A2"],
        )
        assert report["quality_passed"] is True
        assert report["trained_in_this_reproduction"] is False
        assert report["deployment_state_matches_author_source"] is True

        # 任意张量改变都必须硬失败，不能只比较文件名或模型形状。
        broken = dict(state)
        broken["_fc.bias"] = torch.tensor([0.5, -0.25])
        torch.save(broken, deployment)
        try:
            build_author_reid_operational_report(
                source_checkpoint=source,
                deployment_checkpoint=deployment,
                evaluation_summary=evaluation,
                output_dir=root / "broken",
                minimum_macro_top1=0.9,
                expected_class_names=["A1", "A2"],
            )
        except RuntimeError as error:
            assert "逐张量不一致" in str(error)
        else:
            raise AssertionError("逐张量不一致的部署模型被错误放行")
    print("author ReID operational report tests passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

