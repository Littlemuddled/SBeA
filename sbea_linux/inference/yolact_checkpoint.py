"""统一解析作者裸YOLACT权重和本工程可恢复训练checkpoint。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch


def load_yolact_state_dict(path: Path) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """返回可严格加载的模型权重及不含张量的来源元数据。

    作者checkpoint直接是 ``state_dict``；本工程为了支持优化器断点恢复，还会在外层保存
    ``model_state``、``optimizer_state`` 和迭代号。推理只能取 ``model_state``，但必须
    保留外层迭代和初始化来源用于审计，不能静默丢弃。
    """

    path = path.expanduser().resolve()
    payload = torch.load(path, map_location="cpu")
    if not isinstance(payload, dict):
        raise RuntimeError(f"Unsupported YOLACT checkpoint payload: {path}")
    if "model_state" in payload:
        state = payload["model_state"]
        metadata = {
            "format": "sbea_training_checkpoint",
            "path": str(path),
            "iteration": int(payload["iteration"]) if payload.get("iteration") is not None else None,
            "config_name": payload.get("config_name"),
            "num_classes": payload.get("num_classes"),
            "initialization_mode": payload.get("initialization_mode"),
            "root_initialization_mode": payload.get("root_initialization_mode"),
            "initial_checkpoint": payload.get("initial_checkpoint"),
            "backbone_checkpoint": payload.get("backbone_checkpoint"),
        }
    else:
        state = payload
        metadata = {
            "format": "author_bare_state_dict",
            "path": str(path),
            "iteration": None,
            "config_name": None,
            "num_classes": None,
            "initialization_mode": "released_task_weights",
            "root_initialization_mode": "released_task_weights",
            "initial_checkpoint": None,
            "backbone_checkpoint": None,
        }
    if not isinstance(state, dict) or not state:
        raise RuntimeError(f"YOLACT checkpoint has no model state: {path}")
    if not any(str(key).startswith("backbone.layers.") for key in state):
        raise RuntimeError(f"Unsupported YOLACT state_dict keys: {path}")
    if not all(isinstance(value, torch.Tensor) for value in state.values()):
        raise RuntimeError(f"YOLACT model_state contains non-tensor values: {path}")
    metadata["parameter_tensor_count"] = len(state)
    return state, metadata

