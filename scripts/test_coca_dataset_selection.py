#!/usr/bin/env python3
"""回归COCA数据选择只读train且优先修复极端小mask。"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import cv2
import numpy as np

from sbea_linux.evaluation.coca_selection import build_coca_selection_report


def write_dataset(root: Path, areas: list[float], *, fraction: float) -> None:
    annotation_root = root / "annotations"
    annotation_root.mkdir(parents=True)
    payload = {
        "videos": [{"id": 1, "length": len(areas)}],
        "annotations": [
            {
                "id": 1,
                "video_id": 1,
                "areas": areas,
                "segmentations": [
                    {"size": [2, 2], "counts": "04"} for _ in areas
                ],
            }
        ],
    }
    (annotation_root / "instances_train_sub.json").write_text(
        json.dumps(payload), encoding="utf-8"
    )
    if fraction > 0:
        summary = {
            "success": True,
            "source_mode": "session_manifest",
            "background_mode": "source_session_sampled_masked_median",
            "split_session_overlap": False,
            "minimum_visible_mask_fraction_configured": fraction,
            "visible_to_full_ratio_min": fraction,
            "rejected_trajectory_count": 2,
            "maximum_observed_trajectory_attempts": 2,
        }
        validation = {
            "success": True,
            "split_session_overlap": False,
            "generated_frame_count": 33718,
            "clip_count": 2040,
        }
        (root / "coca_summary.json").write_text(
            json.dumps(summary), encoding="utf-8"
        )
        (root / "validation_summary.json").write_text(
            json.dumps(validation), encoding="utf-8"
        )
        assert cv2.imwrite(
            str(root / "coca_source_backgrounds.jpg"),
            np.full((32, 48, 3), 127, dtype=np.uint8),
        )


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="sbea-coca-selection-") as temporary:
        root = Path(temporary)
        author, weak, strong = root / "author", root / "weak", root / "strong"
        write_dataset(author, [80, 100, 200, 1000], fraction=0)
        write_dataset(weak, [1, 20, 200, 1000], fraction=0.05)
        write_dataset(strong, [70, 100, 200, 1000], fraction=0.10)
        report, arrays = build_coca_selection_report(
            candidates=[("weak", weak), ("strong", strong)],
            author_root=author,
        )
        assert report["selected_name"] == "strong"
        assert report["selection_split"] == "train"
        assert report["valid_used_for_selection"] is False
        assert report["test_used_for_selection"] is False
        assert set(arrays) == {"author", "weak", "strong"}

        invalid = root / "invalid"
        write_dataset(invalid, [80, 100, 200, 1000], fraction=0.10)
        summary = json.loads((invalid / "coca_summary.json").read_text())
        summary["background_mode"] = "clip_local_masked_median_legacy"
        (invalid / "coca_summary.json").write_text(json.dumps(summary))
        try:
            build_coca_selection_report(
                candidates=[("invalid", invalid)], author_root=author
            )
        except ValueError:
            pass
        else:
            raise AssertionError("COCA selection accepted a short-clip background")
    print("COCA_DATASET_SELECTION_OK selected=strong invalid_background=1")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
