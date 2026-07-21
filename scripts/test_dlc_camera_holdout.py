#!/usr/bin/env python3
"""DLC相机留出协议的纯CPU回归测试。"""

from __future__ import annotations

import tempfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml

from sbea_linux.data_tools.dlc_camera_holdout import build_camera_holdout_project


def _make_camera(project: Path, scorer: str, camera: str) -> None:
    root = project / "labeled-data" / camera
    root.mkdir(parents=True)
    columns = pd.MultiIndex.from_product(
        [[scorer], ["nose", "tail"], ["x", "y"]],
        names=["scorer", "bodyparts", "coords"],
    )
    indices, rows = [], []
    for index in range(4):
        name = f"img{index:03d}.png"
        image = np.full((64, 64, 3), 30 + index * 20, dtype=np.uint8)
        assert cv2.imwrite(str(root / name), image)
        indices.append(f"labeled-data/{camera}/{name}")
        rows.append([10 + index, 12, 45, 48 - index])
    table = pd.DataFrame(rows, index=indices, columns=columns)
    table.to_hdf(root / f"CollectedData_{scorer}.h5", key="df_with_missing", mode="w")
    table.to_csv(root / f"CollectedData_{scorer}.csv")


def main() -> int:
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        source = root / "source"
        source.mkdir()
        scorer = "tester"
        cameras = ["camera-1", "camera-2", "camera-3", "camera-4"]
        for camera in cameras:
            _make_camera(source, scorer, camera)
        config = {
            "Task": "unit_pose",
            "scorer": scorer,
            "project_path": str(source),
            "TrainingFraction": [0.8],
            "bodyparts": ["nose", "tail"],
            "default_net_type": "resnet_50",
            "default_augmenter": "default",
            "video_sets": {str(root / f"{camera}.avi"): {"crop": "0, 64, 0, 64"} for camera in cameras},
        }
        source_config = source / "config.yaml"
        source_config.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        output = root / "holdout"
        summary = build_camera_holdout_project(
            source_config=source_config,
            output_root=output,
            training_cameras=cameras[:3],
            holdout_camera=cameras[3],
            training_fraction=0.9,
        )
        assert summary["training_image_count"] == 12
        assert summary["holdout_image_count"] == 4
        assert summary["path_overlap_count"] == 0
        assert summary["visualization_sample_count"] == 12
        assert not (output / "labeled-data" / "camera-4").exists()
        for camera in cameras[:3]:
            assert (output / "labeled-data" / camera).is_symlink()
        manifest = pd.read_csv(output / "camera_holdout_manifest.csv")
        assert manifest["split"].value_counts().to_dict() == {"train": 12, "holdout": 4}
        # 完全相同的调用应可安全续跑，不能重复复制或改变划分。
        resumed = build_camera_holdout_project(
            source_config=source_config,
            output_root=output,
            training_cameras=cameras[:3],
            holdout_camera=cameras[3],
            training_fraction=0.9,
        )
        assert resumed["manifest_sha256"] == summary["manifest_sha256"]
        try:
            build_camera_holdout_project(
                source_config=source_config,
                output_root=root / "bad",
                training_cameras=["camera-1", "camera-4"],
                holdout_camera="camera-4",
            )
        except ValueError:
            pass
        else:
            raise AssertionError("Train/holdout camera overlap was not rejected")
    print("dlc_camera_holdout_test=passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

