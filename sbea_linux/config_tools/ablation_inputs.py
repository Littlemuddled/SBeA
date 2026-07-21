"""为选中VisTR/DLC生成四路3D消融所需的分割和2D姿态配置。"""

from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import yaml

from sbea_linux.config import ConfigurationError, load_config


ABLATION_INPUT_STAGES = ["preflight", "sync_check", "segmentation", "pose2d"]


def _json(path: Path, description: str) -> dict[str, Any]:
    path = path.resolve()
    if not path.is_file() or path.stat().st_size == 0:
        raise ConfigurationError(f"{description}缺失或为空: {path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ConfigurationError(f"{description}根节点不是对象: {path}")
    return value


def _file(path: Path, description: str) -> Path:
    path = path.resolve()
    if not path.is_file() or path.stat().st_size == 0:
        raise ConfigurationError(f"{description}缺失或为空: {path}")
    return path


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(4 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _fingerprint(path: Path) -> dict[str, Any]:
    path = _file(path, "消融来源文件")
    return {
        "path": str(path),
        "size_bytes": path.stat().st_size,
        "sha256": _sha256(path),
    }


def _atomic_text(path: Path, text: str, force: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.read_text(encoding="utf-8") != text and not force:
        raise ConfigurationError(f"拒绝覆盖不同内容的消融配置文件: {path}")
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def materialize_ablation_input_config(
    *,
    template_config: Path,
    output_config: Path,
    provenance_output: Path,
    project_name: str,
    output_root: Path,
    cache_root: Path,
    output_stem: str,
    vistr_selection_report: Path,
    dlc_selection_report: Path,
    device: str = "cuda:0",
    validate_config_inputs: bool = True,
    force: bool = False,
) -> dict[str, Any]:
    """物化仅用于2x2消融输入的配置，不要求候选已经通过最终质量门禁。"""

    vistr_path = vistr_selection_report.resolve()
    vistr = _json(vistr_path, "VisTR选模报告")
    if vistr.get("success") is not True:
        raise ConfigurationError("VisTR选模报告本身无效")
    vistr_checkpoint = _file(
        Path(str(vistr.get("selected_checkpoint", ""))), "VisTR选中checkpoint"
    )

    dlc_path = dlc_selection_report.resolve()
    dlc = _json(dlc_path, "DLC选模报告")
    if dlc.get("success") is not True:
        raise ConfigurationError("DLC选模报告本身无效")
    if dlc.get("external_holdout_used_for_selection") is not False:
        raise ConfigurationError("DLC外部相机参与了选模，拒绝生成消融输入")
    dlc_prefix = Path(str(dlc.get("selected_checkpoint_prefix", ""))).resolve()
    dlc_files = [
        _file(Path(str(dlc_prefix) + ".index"), "DLC checkpoint index"),
        _file(Path(str(dlc_prefix) + ".meta"), "DLC checkpoint meta"),
    ]
    data_files = sorted(dlc_prefix.parent.glob(dlc_prefix.name + ".data-*"))
    if not data_files:
        raise ConfigurationError(f"DLC checkpoint缺少data分片: {dlc_prefix}")
    dlc_files.extend(_file(path, "DLC checkpoint data") for path in data_files)

    template = template_config.resolve()
    raw = yaml.safe_load(template.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or raw.get("schema_version") != 1:
        raise ConfigurationError(f"消融模板配置无效: {template}")
    config = copy.deepcopy(raw)
    config["project"] = {
        "name": project_name,
        "output_dir": str(output_root.resolve()),
        "cache_dir": str(cache_root.resolve()),
        "resume": True,
    }
    config["pipeline"] = {"stages": list(ABLATION_INPUT_STAGES)}
    config["dataset"]["output_stem"] = output_stem
    config["visualization"]["enabled"] = True
    config["visualization"]["required"] = True
    config["models"]["segmentation"] = {
        "backend": "vistr",
        "checkpoint": str(vistr_checkpoint),
    }
    config["models"]["pose"] = {
        "backend": "deeplabcut_tensorflow",
        "checkpoint_prefix": str(dlc_prefix),
    }
    config["inference"]["device"] = device
    config["training"] = {"enabled": False}
    config.pop("selected_model_provenance", None)
    config.pop("inputs", None)

    provenance = {
        "schema_version": 1,
        "success": True,
        "scope": "diagnostic_2x2_reconstruction_inputs_only",
        "configuration": str(output_config.resolve()),
        "stages": list(ABLATION_INPUT_STAGES),
        "vistr_quality_passed": vistr.get("quality_passed") is True,
        "dlc_external_holdout_used_for_selection": False,
        "vistr_selection_report": _fingerprint(vistr_path),
        "vistr_checkpoint": _fingerprint(vistr_checkpoint),
        "dlc_selection_report": _fingerprint(dlc_path),
        "dlc_checkpoint_prefix": str(dlc_prefix),
        "dlc_checkpoint_files": [_fingerprint(path) for path in dlc_files],
    }
    yaml_text = yaml.safe_dump(config, sort_keys=False, allow_unicode=True)
    provenance_text = json.dumps(provenance, ensure_ascii=False, indent=2) + "\n"
    validation = output_config.with_suffix(output_config.suffix + ".validation.tmp")
    validation.parent.mkdir(parents=True, exist_ok=True)
    validation.write_text(yaml_text, encoding="utf-8")
    try:
        load_config(validation, check_inputs=validate_config_inputs)
    finally:
        validation.unlink(missing_ok=True)
    _atomic_text(provenance_output.resolve(), provenance_text, force)
    _atomic_text(output_config.resolve(), yaml_text, force)
    return provenance

