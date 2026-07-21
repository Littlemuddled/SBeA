"""把训练权重封装为可校验的模型交付清单。

训练目录中的 ``model_manifest.json`` 是训练与推理之间的明确边界。清单记录模型
结构、输入契约、类别或关键点顺序，以及每个权重文件的 SHA-256；推理配置因此
不需要猜测“最新检查点”，复制损坏或类别顺序不一致也能在运行前被发现。
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sbea.config import PipelineConfig
from sbea.pipeline.runtime import atomic_json


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    """流式计算大文件 SHA-256，避免把完整权重读入内存。"""

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _configuration_sha256(config: PipelineConfig) -> str:
    """对解析后的配置内容做稳定哈希，不依赖 YAML 的缩进或键顺序。"""

    encoded = json.dumps(
        config.raw,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _artifact(stage_root: Path, role: str, path: Path) -> dict[str, Any]:
    """校验并描述一个模型文件；空文件绝不进入交付清单。"""

    resolved = path.resolve()
    if not resolved.is_file() or resolved.stat().st_size == 0:
        raise RuntimeError(f"模型交付文件不存在或为空: {resolved}")
    try:
        display_path = resolved.relative_to(stage_root.resolve()).as_posix()
        relative_to_stage = True
    except ValueError:
        display_path = str(resolved)
        relative_to_stage = False
    return {
        "role": role,
        "path": display_path,
        "relative_to_stage": relative_to_stage,
        "size_bytes": resolved.stat().st_size,
        "sha256": sha256_file(resolved),
    }


def write_model_manifest(
    *,
    config: PipelineConfig,
    model_type: str,
    stage_root: Path,
    summary: dict[str, Any],
) -> Path:
    """按模型类型生成交付清单并返回清单路径。"""

    stage_root = stage_root.resolve()
    dataset = config.raw["dataset"]
    camera_order = [str(camera["name"]) for camera in config.cameras]
    common_contract = {
        "animal_count": int(dataset["animal_count"]),
        "animal_ids": [str(value) for value in dataset["animal_ids"]],
        "camera_order": camera_order,
    }

    if model_type == "yolact":
        architecture = "yolact_plus_resnet50"
        artifacts = [_artifact(stage_root, "inference_weights", stage_root / "model_state.pth")]
        contract = {
            **common_contract,
            "foreground_categories": ["mouse"],
            "foreground_channel": int(summary["mouse_foreground_channel"]),
            "class_count": int(summary["num_classes"]),
        }
        selected_metric = None
    elif model_type == "vistr":
        architecture = "vistr_r101"
        artifacts = [_artifact(stage_root, "inference_checkpoint", stage_root / "checkpoint.pth")]
        contract = {
            **common_contract,
            "instances_per_frame": int(dataset["animal_count"]),
            "clip_length": int(config.raw["inference"]["segmentation_clip_length"]),
        }
        history = summary.get("history", [])
        selected_metric = history[-1] if history else None
    elif model_type == "reid":
        architecture = "efficientnet_b4"
        artifacts = [
            _artifact(stage_root, "inference_weights", stage_root / "best_model_state.pt")
        ]
        reid_config = config.raw["training"]["reid"]
        contract = {
            **common_contract,
            "class_names": [str(value) for value in summary["class_names"]],
            "class_to_index": summary["class_to_index"],
            "input_size": int(reid_config.get("image_size", 224)),
            "normalization": "imagenet",
        }
        selected_metric = {"best_val_accuracy": summary.get("best_val_accuracy")}
    elif model_type == "dlc":
        architecture = "deeplabcut_resnet50_tensorflow"
        latest_prefix = Path(summary["latest_snapshot"]).resolve()
        snapshot_files = sorted(latest_prefix.parent.glob(latest_prefix.name + ".*"))
        if not snapshot_files:
            raise RuntimeError(f"DLC 最新 snapshot 没有任何组成文件: {latest_prefix}")
        artifacts = [
            _artifact(stage_root, f"snapshot_{path.suffix.lstrip('.')}", path)
            for path in snapshot_files
        ]
        contract = {
            **common_contract,
            "keypoints": [str(value) for value in config.raw["pose"]["keypoints"]],
            "checkpoint_prefix": str(latest_prefix),
        }
        selected_metric = {"max_iterations": summary.get("max_iterations")}
    else:
        raise ValueError(f"不支持的模型类型: {model_type}")

    manifest = {
        "schema_version": 1,
        "model_type": model_type,
        "architecture": architecture,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "configuration": {
            "path": str(config.path),
            "sha256": _configuration_sha256(config),
        },
        "training_summary": summary,
        "selected_metric": selected_metric,
        "contract": contract,
        "artifacts": artifacts,
    }
    manifest_path = stage_root / "model_manifest.json"
    atomic_json(manifest_path, manifest)
    validate_model_manifest(manifest_path, verify_hashes=True)
    return manifest_path


def validate_model_manifest(path: Path, *, verify_hashes: bool = True) -> dict[str, Any]:
    """严格校验交付清单及其权重文件，哈希不一致立即失败。"""

    if not path.is_file() or path.stat().st_size == 0:
        raise RuntimeError(f"模型交付清单不存在或为空: {path}")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != 1:
        raise RuntimeError(f"不支持的模型清单版本: {manifest.get('schema_version')}")
    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, list) or not artifacts:
        raise RuntimeError("模型交付清单没有权重文件")
    for item in artifacts:
        artifact_path = Path(item["path"])
        if item.get("relative_to_stage"):
            artifact_path = path.parent / artifact_path
        if not artifact_path.is_file() or artifact_path.stat().st_size != int(
            item["size_bytes"]
        ):
            raise RuntimeError(f"模型文件缺失或大小变化: {artifact_path}")
        if verify_hashes and sha256_file(artifact_path) != item["sha256"]:
            raise RuntimeError(f"模型文件 SHA-256 不匹配: {artifact_path}")
    return manifest
