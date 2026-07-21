#!/usr/bin/env python3
"""Prove same-path external input mutation is rejected before any stage runs."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[2]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--reconstruction-npz", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    return parser.parse_args()


def run(config: Path, device: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable, str(ROOT / "scripts" / "run_pipeline.py"),
            "--config", str(config), "--device", device,
        ],
        cwd=ROOT, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
    )


def flip_last_byte(path: Path) -> int:
    with path.open("r+b") as handle:
        handle.seek(-1, 2)
        original = handle.read(1)[0]
        handle.seek(-1, 2)
        handle.write(bytes([original ^ 0x01]))
    return original


def restore_last_byte(path: Path, value: int) -> None:
    with path.open("r+b") as handle:
        handle.seek(-1, 2)
        handle.write(bytes([value]))


def main() -> int:
    args = parse_args()
    source = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    source_pose = Path(source["inputs"]["pose_root"])
    source_segmentation = Path(source["inputs"]["segmentation_root"])
    camera_names = [str(camera["name"]) for camera in source["dataset"]["cameras"]]
    with tempfile.TemporaryDirectory(prefix="sbea-content-fingerprint-") as temporary:
        root = Path(temporary)
        pose_root = root / "pose"
        segmentation_root = root / "segmentation"
        for camera in camera_names:
            destination = pose_root / camera / "dlc_video_poses.npz"
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source_pose / camera / "dlc_video_poses.npz", destination)
            stem = Path(next(
                item["video"] for item in source["dataset"]["cameras"]
                if str(item["name"]) == camera
            )).stem
            segmentation = (
                segmentation_root / camera / f"{stem}-correctedresult.json"
            )
            segmentation.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(
                source_segmentation / camera / f"{stem}-correctedresult.json",
                segmentation,
            )
        reconstruction = root / "reconstruction.npz"
        shutil.copy2(args.reconstruction_npz, reconstruction)
        source["project"]["name"] = "external_content_fingerprint_test"
        source["project"]["output_dir"] = str(root / "output")
        source["project"]["cache_dir"] = str(root / "cache")
        source["pipeline"]["stages"] = []
        source["inputs"] = {
            "segmentation_root": str(segmentation_root),
            "pose_root": str(pose_root),
            "reconstruction_npz": str(reconstruction),
        }
        config_path = root / "content.yaml"
        config_path.write_text(yaml.safe_dump(source, sort_keys=False), encoding="utf-8")
        first = run(config_path, args.device)
        if first.returncode != 0:
            raise AssertionError(f"Baseline manifest creation failed:\n{first.stdout}")
        manifest_path = root / "output" / "manifest.json"
        before = manifest_path.read_bytes()
        manifest = json.loads(before.decode("utf-8"))
        pose_record = manifest["external_input_fingerprints"]["pose_root"]
        segmentation_record = manifest[
            "external_input_fingerprints"
        ]["segmentation_root"]
        if len(pose_record["consumed_files"]) != len(camera_names):
            raise AssertionError("Manifest did not fingerprint every camera pose NPZ")
        if len(segmentation_record["consumed_files"]) != len(camera_names):
            raise AssertionError("Manifest did not fingerprint every corrected JSON")
        first_camera = camera_names[0]
        video_stem = Path(source["dataset"]["cameras"][0]["video"]).stem
        cases = {
            "pose_root": pose_root / first_camera / "dlc_video_poses.npz",
            "segmentation_root": segmentation_root / first_camera
            / f"{video_stem}-correctedresult.json",
            "reconstruction_npz": reconstruction,
        }
        expected = "external input content changed at the configured path"
        for name, changed in cases.items():
            original = flip_last_byte(changed)
            rejected = run(config_path, args.device)
            restore_last_byte(changed, original)
            if rejected.returncode != 2 or expected not in rejected.stdout:
                raise AssertionError(
                    f"{name} mutation was not rejected:\n{rejected.stdout}"
                )
            if manifest_path.read_bytes() != before:
                raise AssertionError(
                    f"Rejected {name} content mutation modified the manifest"
                )
    print(json.dumps({
        "success": True,
        "same_path_content_change_rejected": True,
        "return_codes": {name: 2 for name in cases},
        "manifest_unchanged": True,
        "fingerprinted_pose_file_count": len(camera_names),
        "fingerprinted_segmentation_file_count": len(camera_names),
        "fingerprinted_reconstruction_file_count": 1,
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
