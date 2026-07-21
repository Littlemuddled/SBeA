"""Deterministic configuration and external-input provenance fingerprints."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Sequence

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


def external_input_fingerprints(
    config: PipelineConfig, configured_stages: Sequence[str] | None = None
) -> dict[str, Any]:
    inputs = config.raw.get("inputs", {})
    result: dict[str, Any] = {}
    active_stages = set(
        map(
            str,
            configured_stages
            if configured_stages is not None
            else config.raw.get("pipeline", {}).get("stages", []),
        )
    )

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

    # ReID会话视频和mask通常很大，只在身份数据/训练链被请求时计算。内容哈希既进入
    # 顶层运行manifest，也会进入数据集摘要，从而能在同路径文件被替换时拒绝续跑。
    if active_stages & {"reid_dataset", "reid_manifest", "reid_train"}:
        reid = config.raw.get("training", {}).get("reid", {})
        sessions = reid.get("sessions", []) if isinstance(reid, dict) else []
        if sessions:
            camera_order = [str(camera["name"]) for camera in config.cameras]
            session_fingerprints = []
            for session in sessions:
                cameras = session["cameras"]
                session_fingerprints.append(
                    {
                        "name": str(session["name"]),
                        "animal_id": str(session["animal_id"]),
                        "split": str(session["split"]),
                        "cameras": [
                            {
                                "name": camera_name,
                                "video": fingerprint_file(
                                    Path(cameras[camera_name]["video"])
                                ),
                                "segmentation_json": fingerprint_file(
                                    Path(cameras[camera_name]["segmentation_json"])
                                ),
                            }
                            for camera_name in camera_order
                        ],
                    }
                )
            result["reid_sessions"] = session_fingerprints

    # 行为流程可以从另一个已验收任务直接接入 id3d。它与外部 NPZ 一样必须按
    # 内容而不是只按路径追踪，否则同名 MAT 被覆盖后会错误续跑旧聚类结果。
    behavior = config.raw.get("behavior", {})
    if isinstance(behavior, dict) and bool(behavior.get("enabled", False)):
        social = behavior.get("social_features", {})
        if isinstance(social, dict):
            id3d_value = social.get("input_id3d")
            if id3d_value is not None:
                result["behavior_input_id3d"] = fingerprint_file(Path(id3d_value))

    return result


def external_input_fingerprint_sha256(fingerprints: dict[str, Any]) -> str:
    return canonical_sha256(fingerprints)
