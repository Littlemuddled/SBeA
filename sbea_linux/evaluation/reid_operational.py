"""审计作者公开 ReID checkpoint，并生成不可与本轮重训混淆的部署来源记录。"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import cv2
import torch


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(4 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _fingerprint(path: Path) -> dict[str, Any]:
    path = path.expanduser().resolve()
    if not path.is_file() or path.stat().st_size == 0:
        raise RuntimeError(f"文件缺失或为空: {path}")
    return {
        "path": str(path),
        "size_bytes": path.stat().st_size,
        "sha256": _sha256(path),
    }


def _json(path: Path) -> dict[str, Any]:
    path = path.resolve()
    if not path.is_file() or path.stat().st_size == 0:
        raise RuntimeError(f"JSON缺失或为空: {path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise RuntimeError(f"JSON根节点必须是对象: {path}")
    return value


def _state_dict(payload: Any, *, path: Path) -> dict[str, torch.Tensor]:
    """兼容作者保存的完整模型、裸 state_dict 和本工程包装格式。"""

    if isinstance(payload, torch.nn.Module):
        payload = payload.state_dict()
    elif isinstance(payload, dict):
        if isinstance(payload.get("model_state"), dict):
            payload = payload["model_state"]
        elif isinstance(payload.get("state_dict"), dict):
            payload = payload["state_dict"]
    if not isinstance(payload, dict) or not payload:
        raise RuntimeError(f"不支持的ReID checkpoint格式: {path}")
    state = {str(key): value for key, value in payload.items()}
    if "_fc.weight" not in state or "_fc.bias" not in state:
        raise RuntimeError(f"ReID checkpoint缺少身份分类头: {path}")
    if any(not isinstance(value, torch.Tensor) for value in state.values()):
        raise RuntimeError(f"ReID state_dict包含非Tensor值: {path}")
    return state


def _load_state(path: Path) -> dict[str, torch.Tensor]:
    # 作者文件是可信的项目发布物；这里需要兼容早期PyTorch保存的完整Module。
    payload = torch.load(path, map_location="cpu")
    return _state_dict(payload, path=path)


def _require_visual(path: Path) -> Path:
    path = path.resolve()
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None or min(image.shape[:2]) < 16 or float(image.std()) < 1e-3:
        raise RuntimeError(f"ReID验证图片不可解码、过小或为空白: {path}")
    return path


def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(value, ensure_ascii=False, indent=2) + "\n"
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def build_author_reid_operational_report(
    *,
    source_checkpoint: Path,
    deployment_checkpoint: Path,
    evaluation_summary: Path,
    output_dir: Path,
    minimum_macro_top1: float,
    expected_class_names: list[str],
) -> dict[str, Any]:
    """逐张量比对公开源模型和Linux部署副本，并核验同域公开验证结果。

    该报告只授权作者权重作为 operational baseline。它不会把作者训练伪装成本轮从零
    训练，也不会把同域验证写成跨场地泛化精度。
    """

    source_checkpoint = source_checkpoint.expanduser().resolve()
    deployment_checkpoint = deployment_checkpoint.expanduser().resolve()
    evaluation_summary = evaluation_summary.expanduser().resolve()
    output_dir = output_dir.expanduser().resolve()
    if not 0.0 < minimum_macro_top1 <= 1.0:
        raise ValueError("minimum_macro_top1必须在(0,1]内")
    if len(expected_class_names) < 2 or len(set(expected_class_names)) != len(
        expected_class_names
    ):
        raise ValueError("expected_class_names必须至少含两个互异身份")

    source_fingerprint = _fingerprint(source_checkpoint)
    deployment_fingerprint = _fingerprint(deployment_checkpoint)
    source_state = _load_state(source_checkpoint)
    deployment_state = _load_state(deployment_checkpoint)
    source_keys = set(source_state)
    deployment_keys = set(deployment_state)
    missing = sorted(source_keys - deployment_keys)
    unexpected = sorted(deployment_keys - source_keys)
    mismatched: list[str] = []
    maximum_absolute_difference = 0.0
    for key in sorted(source_keys & deployment_keys):
        source_tensor = source_state[key].detach().cpu()
        deployment_tensor = deployment_state[key].detach().cpu()
        if source_tensor.shape != deployment_tensor.shape or source_tensor.dtype != deployment_tensor.dtype:
            mismatched.append(key)
            continue
        if not torch.equal(source_tensor, deployment_tensor):
            mismatched.append(key)
            if source_tensor.is_floating_point():
                difference = float(
                    (source_tensor - deployment_tensor).abs().max().item()
                )
                maximum_absolute_difference = max(
                    maximum_absolute_difference, difference
                )
    states_match = not missing and not unexpected and not mismatched
    if not states_match:
        raise RuntimeError(
            "作者源ReID和Linux部署checkpoint逐张量不一致: "
            f"missing={missing[:5]} unexpected={unexpected[:5]} "
            f"mismatched={mismatched[:5]}"
        )

    evaluation = _json(evaluation_summary)
    if evaluation.get("success") is not True:
        raise RuntimeError("作者ReID公开同域验证没有成功完成")
    if Path(str(evaluation.get("checkpoint", ""))).resolve() != deployment_checkpoint:
        raise RuntimeError("作者ReID验证报告使用的不是本次Linux部署checkpoint")
    if evaluation.get("split") != "val":
        raise RuntimeError("作者ReID operational门禁必须使用公开val，不接受训练集或test冒充")
    class_names = [str(value) for value in evaluation.get("class_names", [])]
    if class_names != expected_class_names:
        raise RuntimeError(
            f"作者ReID类别顺序不一致: {class_names} != {expected_class_names}"
        )
    class_count = int(deployment_state["_fc.weight"].shape[0])
    if class_count != len(expected_class_names):
        raise RuntimeError(
            f"作者ReID输出类别数{class_count}与配置{len(expected_class_names)}不一致"
        )
    macro_top1 = float(evaluation.get("macro_top1_accuracy", -1.0))
    quality_passed = macro_top1 >= minimum_macro_top1
    if not quality_passed:
        raise RuntimeError(
            f"作者ReID同域macro Top-1 {macro_top1:.6f}低于门槛{minimum_macro_top1:.6f}"
        )

    visual_paths = []
    for value in evaluation.get("output_files", []):
        candidate = Path(value)
        if not candidate.is_absolute():
            candidate = evaluation_summary.parent / candidate
        if candidate.suffix.lower() in {".png", ".jpg", ".jpeg"}:
            visual_paths.append(_require_visual(candidate))
    if len(visual_paths) < 2:
        raise RuntimeError("作者ReID公开验证至少需要混淆矩阵和错误样本两张图片")

    output_dir.mkdir(parents=True, exist_ok=True)
    model_record_path = output_dir / "author_reid_model_record.json"
    report_path = output_dir / "author_reid_operational_report.json"
    model_record = {
        "success": True,
        "initialization_mode": "author_released_checkpoint",
        "trained_in_this_reproduction": False,
        "author_released_checkpoint": True,
        "source_checkpoint": source_fingerprint,
        "deployment_checkpoint": str(deployment_checkpoint),
        "deployment_checkpoint_fingerprint": deployment_fingerprint,
        "deployment_state_matches_author_source": True,
        "tensor_count": len(source_state),
        "missing_keys": missing,
        "unexpected_keys": unexpected,
        "mismatched_keys": mismatched,
        "maximum_absolute_tensor_difference": maximum_absolute_difference,
        "note": "Linux部署文件仅改变序列化包装；所有模型张量与作者公开源文件逐项完全一致。",
    }
    _atomic_json(model_record_path, model_record)
    report = {
        "success": True,
        "quality_passed": True,
        "operational_baseline": True,
        "author_released_checkpoint": True,
        "trained_in_this_reproduction": False,
        "evaluation_used_for_training_or_selection": False,
        "deployment_state_matches_author_source": True,
        "source_checkpoint": str(source_checkpoint),
        "deployment_checkpoint": str(deployment_checkpoint),
        "model_record": str(model_record_path),
        "evaluation_summary": str(evaluation_summary),
        "evaluation_scope": "author_released_50cm_checkpoint_on_public_50cm_same_domain_validation",
        "macro_top1_accuracy": macro_top1,
        "minimum_macro_top1": minimum_macro_top1,
        "class_names": expected_class_names,
        "output_files": [str(path) for path in visual_paths],
        "note": "该模型只作为完整Python流水线的作者权重operational baseline；本轮公开数据重训精度另行报告且不被替换。",
    }
    _atomic_json(report_path, report)
    return report

