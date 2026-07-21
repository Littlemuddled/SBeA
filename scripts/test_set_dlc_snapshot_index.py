#!/usr/bin/env python3
"""DLC snapshotindex独立配置写入不覆盖源配置的回归。"""

from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

import yaml


def main() -> int:
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        source = root / "config.yaml"
        output = root / "diagnostic.yaml"
        source.write_text("snapshotindex: -1\nproject_path: /tmp/project\n")
        subprocess.run(
            [
                sys.executable,
                str(Path(__file__).with_name("set_dlc_snapshot_index.py")),
                "--config",
                str(source),
                "--output-config",
                str(output),
                "--snapshot-index",
                "all",
            ],
            check=True,
        )
        assert yaml.safe_load(source.read_text())["snapshotindex"] == -1
        assert yaml.safe_load(output.read_text())["snapshotindex"] == "all"
    print("SET_DLC_SNAPSHOT_INDEX_TEST_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
