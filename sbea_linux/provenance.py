"""Deterministic configuration and external-input provenance fingerprints."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from .config import ConfigurationError, PipelineConfig


def canonical_sha256(payload: Any) -> str:
    encoded = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def configuration_fingerprint(config: PipelineConfig, device: str) -> str:
    return canonical_sha256({"config": config.raw, "device": device})


def fingerprint_file(path: Path, relative_to: Path | None = None) -> dict[str, Any]:
    if not path.is_file() or path.stat().st_size == 0:
        raise ConfigurationError(f"External input is missing or empty: {path}")
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(4 * 1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    display = path.relative_to(relative_to) if relative_to is not None else path
    return {
        "path": display.as_posix(),
        "size_bytes": path.stat().st_size,
        "sha256": digest.hexdigest(),
    }


def external_input_fingerprints(config: PipelineConfig) -> dict[str, Any]:
    inputs = config.raw.get("inputs", {})
    result: dict[str, Any] = {}

    segmentation_value = inputs.get("segmentation_root")
    if segmentation_value is not None:
        root = Path(segmentation_value)
        files = []
        for camera in config.cameras:
            stem = Path(camera["video"]).stem
            path = root / str(camera["name"]) / f"{stem}-correctedresult.json"
            files.append(fingerprint_file(path, root))
        result["segmentation_root"] = {
            "root": str(root),
            "consumed_files": files,
        }

    pose_value = inputs.get("pose_root")
    if pose_value is not None:
        root = Path(pose_value)
        files = [
            fingerprint_file(root / str(camera["name"]) / "dlc_video_poses.npz", root)
            for camera in config.cameras
        ]
        result["pose_root"] = {
            "root": str(root),
            "consumed_files": files,
        }

    reconstruction_value = inputs.get("reconstruction_npz")
    if reconstruction_value is not None:
        path = Path(reconstruction_value)
        result["reconstruction_npz"] = fingerprint_file(path)

    return result


def external_input_fingerprint_sha256(fingerprints: dict[str, Any]) -> str:
    return canonical_sha256(fingerprints)
