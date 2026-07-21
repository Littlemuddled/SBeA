#!/usr/bin/env python3
"""验证外部行为 id3d 在同一路径被改写后不能续跑旧结果。"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    return parser.parse_args()


def run(config: Path, device: str) -> subprocess.CompletedProcess[str]:
    """只创建/复核manifest，不启动UMAP、ACA或模型。"""

    return subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "run_pipeline.py"),
            "--config",
            str(config),
            "--device",
            device,
        ],
        cwd=ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )


def main() -> int:
    args = parse_args()
    source = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    source_id3d = Path(source["behavior"]["social_features"]["input_id3d"])
    if not source_id3d.is_file() or source_id3d.stat().st_size == 0:
        raise ValueError(f"Missing non-empty source id3d: {source_id3d}")

    with tempfile.TemporaryDirectory(prefix="sbea-behavior-content-") as temporary:
        root = Path(temporary)
        copied_id3d = root / "input-id3d.mat"
        shutil.copy2(source_id3d, copied_id3d)
        source["project"]["name"] = "behavior_input_content_fingerprint_test"
        source["project"]["output_dir"] = str(root / "output")
        source["project"]["cache_dir"] = str(root / "cache")
        source["pipeline"]["stages"] = []
        source["behavior"]["social_features"]["input_id3d"] = str(copied_id3d)
        config_path = root / "config.yaml"
        config_path.write_text(
            yaml.safe_dump(source, sort_keys=False), encoding="utf-8"
        )

        baseline = run(config_path, args.device)
        if baseline.returncode != 0:
            raise AssertionError(f"Baseline manifest creation failed:\n{baseline.stdout}")
        manifest_path = root / "output" / "manifest.json"
        before = manifest_path.read_bytes()
        manifest = json.loads(before.decode("utf-8"))
        record = manifest["external_input_fingerprints"]["behavior_input_id3d"]
        if record["size_bytes"] != copied_id3d.stat().st_size or not record["sha256"]:
            raise AssertionError("Manifest behavior id3d fingerprint is incomplete")

        # 只改最后一个字节，路径和文件大小保持不变，专门验证内容哈希门禁。
        with copied_id3d.open("r+b") as handle:
            handle.seek(-1, 2)
            original = handle.read(1)[0]
            handle.seek(-1, 2)
            handle.write(bytes([original ^ 0x01]))
        rejected = run(config_path, args.device)
        with copied_id3d.open("r+b") as handle:
            handle.seek(-1, 2)
            handle.write(bytes([original]))

        expected = "external input content changed at the configured path"
        if rejected.returncode != 2 or expected not in rejected.stdout:
            raise AssertionError(
                f"Same-path behavior id3d mutation was not rejected:\n{rejected.stdout}"
            )
        if manifest_path.read_bytes() != before:
            raise AssertionError("Rejected behavior input mutation modified manifest")

    print(
        json.dumps(
            {
                "success": True,
                "same_path_behavior_id3d_change_rejected": True,
                "return_code": 2,
                "manifest_unchanged": True,
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
