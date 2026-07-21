#!/usr/bin/env python3
"""验证DLC内部评价可进入相机软链接，且不会读取外部holdout标签。"""

from __future__ import annotations

import sys
import tempfile
import csv
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sbea_linux.evaluation.dlc import _read_metrics, collected_data_files  # noqa: E402


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="sbea-dlc-labels-") as directory:
        root = Path(directory).resolve()
        source = root / "source"
        project = root / "project"
        labeled = project / "labeled-data"
        labeled.mkdir(parents=True)
        configured = [f"valid-mouse-camera-{index}" for index in (1, 2, 3)]
        for folder_name in [*configured, "valid-mouse-camera-4"]:
            source_folder = source / folder_name
            source_folder.mkdir(parents=True)
            (source_folder / "CollectedData_sbea.h5").write_bytes(
                (folder_name + "-labels").encode()
            )
            (labeled / folder_name).symlink_to(source_folder, target_is_directory=True)
        config = project / "config.yaml"
        config.write_text(
            yaml.safe_dump(
                {
                    "video_sets": {
                        str(root / f"{folder_name}.avi"): {"crop": "0, 640, 0, 480"}
                        for folder_name in configured
                    }
                },
                sort_keys=False,
            ),
            encoding="utf-8",
        )
        found = collected_data_files(config)
        assert len(found) == 3
        assert [path.parent.name for path in found] == configured
        assert all("camera-4" not in str(path) for path in found)

        # 配置声明的任一相机没有标签时必须失败，不能悄悄用其余相机继续。
        (labeled / configured[1]).unlink()
        try:
            collected_data_files(config)
        except RuntimeError as error:
            assert "directory is missing" in str(error)
        else:
            raise AssertionError("DLC内部评价接受了缺失相机标签")
        metrics = root / "CombinedEvaluation-results.csv"
        fields = [
            "Training iterations:",
            "Train error(px)",
            "Test error(px)",
            "Train error with p-cutoff",
            "Test error with p-cutoff",
        ]
        with metrics.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            for iteration in (650_000, 550_000, 600_000):
                writer.writerow(
                    {
                        "Training iterations:": iteration,
                        "Train error(px)": 3.5,
                        "Test error(px)": 5.5,
                        "Train error with p-cutoff": 3.4,
                        "Test error with p-cutoff": 5.3,
                    }
                )
        rows = _read_metrics(metrics)
        assert [int(row["Training iterations:"]) for row in rows] == [
            550_000,
            600_000,
            650_000,
        ]
    print("DLC_EVALUATION_LABEL_DISCOVERY_OK symlinks=3 holdout_excluded=1")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
