#!/usr/bin/env python3
"""为内部模型E2E准备可审计的独立训练/评价证据。

只复制已经真实生成的JSON；不会重写指标、补空结果或修改checkpoint。每个目标文件
都记录源文件和SHA-256，最终审计可以据此追溯评价来源。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def copy_record(source: Path, target: Path) -> dict[str, object]:
    source = source.resolve()
    if not source.is_file() or source.stat().st_size == 0:
        raise FileNotFoundError(f"评价证据缺失或为空: {source}")
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".tmp")
    shutil.copy2(source, temporary)
    os.replace(temporary, target)
    source_sha = digest(source)
    target_sha = digest(target)
    if source_sha != target_sha or source.stat().st_size != target.stat().st_size:
        raise RuntimeError(f"证据复制后SHA/大小不一致: {source} -> {target}")
    return {
        "source": str(source),
        "target": str(target),
        "size_bytes": target.stat().st_size,
        "sha256": target_sha,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, required=True)
    for name in (
        "yolact_valid", "yolact_test", "yolact_training",
        "vistr_valid", "vistr_test", "vistr_training",
        "reid_cross_session", "reid_training",
        "dlc_public_pose", "dlc_training",
    ):
        parser.add_argument(f"--{name.replace('_', '-')}", type=Path, required=True)
    args = parser.parse_args()
    root = args.output_root.resolve()
    records = {}
    mapping = {
        "yolact_valid": root / "evaluation/yolact_valid/evaluation_summary.json",
        "yolact_test": root / "evaluation/yolact_test/evaluation_summary.json",
        "yolact_training": root / "training/yolact_model/training_summary.json",
        "vistr_valid": root / "evaluation/vistr_valid/evaluation_summary.json",
        "vistr_test": root / "evaluation/vistr_test/evaluation_summary.json",
        "vistr_training": root / "training/vistr_model/training_summary.json",
        "reid_cross_session": root / "evaluation/reid_cross_session/evaluation_summary.json",
        "reid_training": root / "training/reid_model/training_summary.json",
        "dlc_public_pose": root / "evaluation/dlc_public_pose/evaluation_summary.json",
        "dlc_training": root / "training/dlc_model/training_summary.json",
    }
    for name, target in mapping.items():
        records[name] = copy_record(getattr(args, name), target)
    manifest = {
        "success": True,
        "scope": "internal model E2E independent evaluation bundle",
        "records": records,
    }
    manifest_path = root / "evaluation_bundle_manifest.json"
    temporary = manifest_path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, manifest_path)
    print(json.dumps(manifest, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
