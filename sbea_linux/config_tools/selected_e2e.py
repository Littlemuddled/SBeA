"""把各模型的独立选优结果物化为一个严格的公开数据端到端配置。

这里刻意不做“找最新文件”或“状态非零也继续”的宽松处理。每个模型必须先在各自
验证协议中通过质量门禁，报告中声明的checkpoint必须真实存在，评价必须确实使用该
checkpoint。物化后的配置只运行推理和行为阶段，训练证据则写入独立provenance JSON，
便于最终审计追溯，而不会把外部长训伪装成统一流水线内部刚刚完成的训练。
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import cv2
import yaml

from sbea_linux.config import ConfigurationError, load_config


FINAL_STAGES = [
    "preflight",
    "sync_check",
    "segmentation",
    "pose2d",
    "reconstruction",
    "identity",
    "quality_report",
    "social_features",
    "behavior_l1",
    "behavior_l2_init",
    "behavior_l2_aca",
    "behavior_map",
    "behavior_consensus",
]

STRICT_QUALITY = {
    "fail_on_threshold": True,
    "max_nan_fraction": 0.0,
    "max_mean_reprojection_px": 50.0,
    "max_p95_reprojection_px": 100.0,
    "max_frame_mean_reprojection_px": 100.0,
    "max_camera_p95_reprojection_px": 300.0,
    "maximum_identity_switch_frames": 2,
    "maximum_point_jump": 300.0,
    "maximum_bone_length": 300.0,
    "top_k_reprojection_frames": 8,
}


def _json(path: Path, *, name: str) -> dict[str, Any]:
    path = path.expanduser().resolve()
    if not path.is_file() or path.stat().st_size == 0:
        raise ConfigurationError(f"{name}缺失或为空: {path}")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ConfigurationError(f"{name}不是合法JSON: {path}: {error}") from error
    if not isinstance(value, dict):
        raise ConfigurationError(f"{name}根节点必须是对象: {path}")
    return value


def _absolute_path(value: Any, *, name: str, file: bool = True) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ConfigurationError(f"{name}必须是非空绝对路径")
    path = Path(value).expanduser()
    if not path.is_absolute():
        raise ConfigurationError(f"{name}必须是绝对路径: {path}")
    path = path.resolve()
    valid = path.is_file() if file else path.is_dir()
    if not valid or (file and path.stat().st_size == 0):
        kind = "文件" if file else "目录"
        raise ConfigurationError(f"{name}{kind}缺失或为空: {path}")
    return path


def _require_true(payload: dict[str, Any], key: str, *, name: str) -> None:
    if payload.get(key) is not True:
        raise ConfigurationError(f"{name}.{key}没有明确为true，拒绝物化最终配置")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(4 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _fingerprint(path: Path) -> dict[str, Any]:
    if not path.is_file() or path.stat().st_size == 0:
        raise ConfigurationError(f"审计文件缺失或为空: {path}")
    return {
        "path": str(path.resolve()),
        "size_bytes": path.stat().st_size,
        "sha256": _sha256(path),
    }


def _require_image(path: Path, *, name: str) -> dict[str, Any]:
    path = path.resolve()
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None or image.size == 0 or min(image.shape[:2]) < 16:
        raise ConfigurationError(f"{name}无法解码或尺寸过小: {path}")
    if float(image.std()) < 1e-3:
        raise ConfigurationError(f"{name}是空白常量图: {path}")
    result = _fingerprint(path)
    result["shape"] = list(image.shape)
    return result


def _checkpoint_prefix_fingerprints(prefix: Path) -> list[dict[str, Any]]:
    prefix = prefix.resolve()
    required = [Path(str(prefix) + ".index"), Path(str(prefix) + ".meta")]
    data_files = sorted(prefix.parent.glob(prefix.name + ".data-*"))
    if not data_files:
        raise ConfigurationError(f"DLC checkpoint没有data分片: {prefix}")
    return [_fingerprint(path) for path in [*required, *data_files]]


def _same_path(left: Any, right: Path, *, name: str) -> None:
    if not isinstance(left, str) or Path(left).resolve() != right.resolve():
        raise ConfigurationError(f"{name}路径不一致: {left!r} != {right}")


def _atomic_text(path: Path, text: str, *, force: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        old = path.read_text(encoding="utf-8")
        if old == text:
            return
        if not force:
            raise ConfigurationError(f"拒绝覆盖内容不同的已有文件: {path}")
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def _check_output_compatibility(path: Path, text: str, *, force: bool) -> None:
    """在写任一最终文件前预检全部目标，避免只落下一半产物。"""

    if not path.exists():
        return
    if not path.is_file():
        raise ConfigurationError(f"输出目标存在但不是文件: {path}")
    if path.read_text(encoding="utf-8") != text and not force:
        raise ConfigurationError(f"拒绝覆盖内容不同的已有文件: {path}")


def _verified_fingerprint(entry: Any, *, name: str) -> Path:
    """复核来源清单中的单个文件，不依赖模型框架或pycocotools。"""

    if not isinstance(entry, dict):
        raise ConfigurationError(f"来源清单条目不是对象: {name}")
    path = _absolute_path(entry.get("path"), name=name)
    expected_size = int(entry.get("size_bytes", -1))
    expected_digest = str(entry.get("sha256", ""))
    if path.stat().st_size != expected_size:
        raise ConfigurationError(
            f"来源文件大小已经变化: {name}: {path.stat().st_size} != {expected_size}"
        )
    actual_digest = _sha256(path)
    if actual_digest != expected_digest:
        raise ConfigurationError(
            f"来源文件SHA-256已经变化: {name}: {actual_digest} != {expected_digest}"
        )
    return path


def verify_selected_provenance(
    *, raw_config: dict[str, Any], config_path: Path
) -> dict[str, Any] | None:
    """验证最终配置、选中模型和独立长训证据之间的一致性。

    返回``None``表示旧配置没有独立选优清单；一旦声明清单，就必须完整通过所有校验，
    不允许退回旧模式。
    """

    value = raw_config.get("selected_model_provenance")
    if value is None:
        return None
    provenance_path = _absolute_path(value, name="selected_model_provenance")
    payload = _json(provenance_path, name="selected_model_provenance")
    _require_true(payload, "success", name="selected_model_provenance")
    if Path(str(payload.get("configuration", ""))).resolve() != config_path.resolve():
        raise ConfigurationError("来源清单指向了不同的最终配置")
    required = {
        "yolact_reproduction_branch",
        "segmentation",
        "pose",
        "identity",
        "dataset_bridge",
        "diagnostic_ablation",
    }
    missing = sorted(required - set(payload))
    if missing:
        raise ConfigurationError(f"来源清单缺少章节: {missing}")
    generated_bridge = payload["dataset_bridge"].get(
        "generated_from_selected_yolact_in_this_run"
    )
    if not isinstance(generated_bridge, bool):
        raise ConfigurationError("COCA/SBM-VIS数据关系没有明确记录为布尔值")
    if payload["yolact_reproduction_branch"].get("used_as_final_segmentation_backend") is not False:
        raise ConfigurationError("YOLACT被错误声明成最终VisTR后端")

    _verified_fingerprint(payload["dataset_bridge"]["annotation"], name="dataset_bridge.annotation")
    _verified_fingerprint(payload["diagnostic_ablation"]["report"], name="diagnostic_ablation.report")
    yolact_checkpoint = _verified_fingerprint(
        payload["yolact_reproduction_branch"]["selected_checkpoint"],
        name="yolact.selected_checkpoint",
    )
    if generated_bridge:
        if payload["dataset_bridge"].get("type") != "python_yolact_derived_coca":
            raise ConfigurationError("Python COCA来源类型声明错误")
        bridge_selection = _verified_fingerprint(
            payload["dataset_bridge"].get("selection_report"),
            name="dataset_bridge.selection_report",
        )
        _verified_fingerprint(
            payload["dataset_bridge"].get("generation_summary"),
            name="dataset_bridge.generation_summary",
        )
        source_manifest = _verified_fingerprint(
            payload["dataset_bridge"].get("source_manifest"),
            name="dataset_bridge.source_manifest",
        )
        source_payload = _json(source_manifest, name="dataset_bridge.source_manifest")
        source_provenance = source_payload.get("provenance", {})
        _same_path(
            source_provenance.get("selected_checkpoint"),
            yolact_checkpoint,
            name="Python COCA源manifest的YOLACT checkpoint",
        )
        _same_path(
            source_provenance.get("selection_report"),
            Path(payload["yolact_reproduction_branch"]["selection_report"]["path"]),
            name="Python COCA源manifest的YOLACT选模报告",
        )
        bridge_payload = _json(bridge_selection, name="dataset_bridge.selection_report")
        if (
            bridge_payload.get("selection_split") != "train"
            or bridge_payload.get("valid_used_for_selection") is not False
            or bridge_payload.get("test_used_for_selection") is not False
        ):
            raise ConfigurationError("Python COCA数据选择使用了valid/test")
    elif payload["dataset_bridge"].get("type") != "author_released_coca_derived_sbm_vis":
        raise ConfigurationError("作者公开COCA来源类型声明错误")
    vistr_checkpoint = _verified_fingerprint(
        payload["segmentation"]["selected_checkpoint"], name="vistr.selected_checkpoint"
    )
    reid_checkpoint = _verified_fingerprint(
        payload["identity"]["selected_checkpoint"], name="reid.selected_checkpoint"
    )
    provenance_reports = [
        ("yolact_reproduction_branch", "selection_report"),
        ("segmentation", "selection_report"),
        ("pose", "selection_report"),
        ("pose", "quality_report"),
        ("identity", "quality_report"),
    ]
    if "external_test_report" in payload["segmentation"]:
        provenance_reports.append(("segmentation", "external_test_report"))
    if "operational_report" in payload["identity"]:
        provenance_reports.append(("identity", "operational_report"))
    elif "selection_report" in payload["identity"]:
        provenance_reports.append(("identity", "selection_report"))
    else:
        provenance_reports.append(("identity", "aggregate_report"))
    for section, key in provenance_reports:
        _verified_fingerprint(payload[section][key], name=f"{section}.{key}")
    dlc_files = payload["pose"].get("checkpoint_files")
    if not isinstance(dlc_files, list) or len(dlc_files) < 3:
        raise ConfigurationError("DLC checkpoint来源分片不完整")
    verified_dlc_files = [
        _verified_fingerprint(entry, name=f"pose.checkpoint_files[{index}]")
        for index, entry in enumerate(dlc_files)
    ]
    models = raw_config.get("models", {})
    if Path(str(models.get("segmentation", {}).get("checkpoint", ""))).resolve() != vistr_checkpoint:
        raise ConfigurationError("最终配置VisTR路径与选优来源不一致")
    if Path(str(models.get("identity", {}).get("checkpoint", ""))).resolve() != reid_checkpoint:
        raise ConfigurationError("最终配置ReID路径与选优来源不一致")
    dlc_prefix = Path(str(payload["pose"].get("selected_checkpoint_prefix", ""))).resolve()
    if Path(str(models.get("pose", {}).get("checkpoint_prefix", ""))).resolve() != dlc_prefix:
        raise ConfigurationError("最终配置DLC路径与选优来源不一致")
    if not all(path.name.startswith(dlc_prefix.name + ".") for path in verified_dlc_files):
        raise ConfigurationError("DLC分片不属于选中的checkpoint prefix")
    if yolact_checkpoint == vistr_checkpoint:
        raise ConfigurationError("YOLACT复现权重和最终VisTR权重被错误混为同一文件")
    return payload


def materialize_selected_e2e(
    *,
    template_config: Path,
    output_config: Path,
    provenance_output: Path,
    project_name: str,
    output_root: Path,
    cache_root: Path,
    output_stem: str,
    yolact_selection_report: Path,
    vistr_selection_report: Path,
    dlc_selection_report: Path,
    dlc_quality_report: Path,
    ablation_report: Path,
    coca_dataset_root: Path,
    vistr_external_test_report: Path | None = None,
    coca_dataset_selection_report: Path | None = None,
    reid_aggregate_report: Path | None = None,
    reid_quality_report: Path | None = None,
    reid_final_report: Path | None = None,
    reid_operational_report: Path | None = None,
    device: str = "cuda:0",
    validate_config_inputs: bool = True,
    force: bool = False,
) -> dict[str, Any]:
    """验证所有选模证据并输出不可含糊的最终配置与来源清单。"""

    template_config = template_config.resolve()
    output_config = output_config.resolve()
    provenance_output = provenance_output.resolve()
    output_root = output_root.resolve()
    cache_root = cache_root.resolve()
    if not project_name.strip() or not output_stem.strip():
        raise ConfigurationError("project_name和output_stem不能为空")
    if not output_root.is_absolute() or not cache_root.is_absolute():
        raise ConfigurationError("最终output/cache目录必须是绝对路径")
    if output_root == cache_root or output_root in cache_root.parents or cache_root in output_root.parents:
        raise ConfigurationError("最终output和cache目录不能相同或互相嵌套")

    # YOLACT是公开分割复现分支。最终视频实例分割仍使用VisTR，因此来源清单必须明确
    # 标记其不直接作为最终segmentation backend，避免制造并不存在的模型连接。
    yolact_path = yolact_selection_report.resolve()
    yolact = _json(yolact_path, name="YOLACT选优报告")
    _require_true(yolact, "success", name="YOLACT选优报告")
    _require_true(yolact, "quality_passed", name="YOLACT选优报告")
    _require_true(yolact, "test_evaluation_performed", name="YOLACT选优报告")
    yolact_checkpoint = _absolute_path(
        yolact.get("selected_checkpoint"), name="YOLACT selected_checkpoint"
    )
    yolact_valid = yolact_path.parent / "valid" / f"iteration_{int(yolact['selected_iteration']):06d}" / "evaluation_summary.json"
    yolact_test = yolact_path.parent / "test" / "selected_candidate" / "evaluation_summary.json"
    for name, path in (("YOLACT valid评价", yolact_valid), ("YOLACT test评价", yolact_test)):
        summary = _json(path, name=name)
        _require_true(summary, "success", name=name)
        _same_path(summary.get("checkpoint"), yolact_checkpoint, name=f"{name}.checkpoint")
    yolact_visuals = [
        _require_image(yolact_path.parent / "valid_selection.png", name="YOLACT选优曲线"),
        _require_image(yolact_path.parent / "selected_valid_montage.jpg", name="YOLACT选中结果拼图"),
    ]

    vistr_path = vistr_selection_report.resolve()
    vistr = _json(vistr_path, name="VisTR选优报告")
    _require_true(vistr, "success", name="VisTR选优报告")
    _require_true(vistr, "quality_passed", name="VisTR选优报告")
    vistr_checkpoint = _absolute_path(
        vistr.get("selected_checkpoint"), name="VisTR selected_checkpoint"
    )
    vistr_valid = vistr_path.parent / "valid" / f"epoch_{int(vistr['selected_epoch']):04d}" / "evaluation_summary.json"
    valid_summary = _json(vistr_valid, name="VisTR valid评价")
    _require_true(valid_summary, "success", name="VisTR valid评价")
    _same_path(
        valid_summary.get("checkpoint"), vistr_checkpoint,
        name="VisTR valid评价.checkpoint",
    )
    vistr_external_path: Path | None = None
    vistr_external_visuals: list[dict[str, Any]] = []
    if vistr_external_test_report is None:
        _require_true(vistr, "test_evaluation_performed", name="VisTR选优报告")
        vistr_test = (
            vistr_path.parent / "test" / "selected_candidate" / "evaluation_summary.json"
        )
    else:
        if vistr.get("test_evaluation_performed") is not False:
            raise ConfigurationError("外部test模式要求valid选模报告明确声明未执行test")
        vistr_external_path = vistr_external_test_report.resolve()
        external = _json(vistr_external_path, name="VisTR外部test门禁")
        _require_true(external, "success", name="VisTR外部test门禁")
        _require_true(external, "quality_passed", name="VisTR外部test门禁")
        if (
            external.get("test_used_for_selection") is not False
            or external.get("external_test_performed_after_valid_selection") is not True
        ):
            raise ConfigurationError("VisTR外部test时序或数据隔离声明无效")
        _same_path(
            external.get("selection_report"), vistr_path,
            name="VisTR外部test的valid选模报告",
        )
        if external.get("selection_report_sha256") != _sha256(vistr_path):
            raise ConfigurationError("VisTR外部test记录的选模报告SHA-256不一致")
        vistr_test = _absolute_path(
            external.get("candidate_summary"), name="VisTR外部test候选评价"
        )
        author_test = _absolute_path(
            external.get("author_summary"), name="VisTR外部test作者评价"
        )
        if external.get("candidate_summary_sha256") != _sha256(vistr_test):
            raise ConfigurationError("VisTR外部候选评价SHA-256不一致")
        if external.get("author_summary_sha256") != _sha256(author_test):
            raise ConfigurationError("VisTR外部作者评价SHA-256不一致")
        author_test_summary = _json(author_test, name="VisTR外部test作者评价")
        _require_true(author_test_summary, "success", name="VisTR外部test作者评价")
        if author_test_summary.get("split") != "test":
            raise ConfigurationError("VisTR作者外部评价不是test split")
        vistr_external_visuals.append(
            _require_image(
                vistr_external_path.parent / "vistr_external_test_comparison.png",
                name="VisTR外部test对比图",
            )
        )
    test_summary = _json(vistr_test, name="VisTR test评价")
    _require_true(test_summary, "success", name="VisTR test评价")
    _same_path(
        test_summary.get("checkpoint"), vistr_checkpoint,
        name="VisTR test评价.checkpoint",
    )
    if test_summary.get("split") != "test":
        raise ConfigurationError("VisTR候选评价不是test split")
    for name, path in (("VisTR valid评价", vistr_valid), ("VisTR test评价", vistr_test)):
        summary = _json(path, name=name)
        _require_true(summary, "success", name=name)
        _same_path(summary.get("checkpoint"), vistr_checkpoint, name=f"{name}.checkpoint")
    vistr_visuals = [
        _require_image(vistr_path.parent / "valid_selection.png", name="VisTR选优曲线"),
        _require_image(vistr_path.parent / "selected_valid_montage.jpg", name="VisTR选中结果拼图"),
        *vistr_external_visuals,
    ]

    dlc_selection_path = dlc_selection_report.resolve()
    dlc_selection = _json(dlc_selection_path, name="DLC选优报告")
    _require_true(dlc_selection, "success", name="DLC选优报告")
    if dlc_selection.get("external_holdout_used_for_selection") is not False:
        raise ConfigurationError("DLC外部相机被用于选模，拒绝存在泄漏的最终配置")
    dlc_prefix = Path(str(dlc_selection.get("selected_checkpoint_prefix", ""))).resolve()
    dlc_checkpoint_files = _checkpoint_prefix_fingerprints(dlc_prefix)
    dlc_quality_path = dlc_quality_report.resolve()
    dlc_quality = _json(dlc_quality_path, name="DLC外部留出门禁")
    _require_true(dlc_quality, "quality_passed", name="DLC外部留出门禁")
    dlc_candidate = _absolute_path(
        dlc_quality.get("candidate_summary"), name="DLC候选外部评价"
    )
    candidate_summary = _json(dlc_candidate, name="DLC候选外部评价")
    _require_true(candidate_summary, "evaluation_completed", name="DLC候选外部评价")
    _same_path(candidate_summary.get("checkpoint_prefix"), dlc_prefix, name="DLC候选评价checkpoint")
    dlc_visuals = [
        _require_image(Path(dlc_selection["outputs"]["selection_png"]), name="DLC选优曲线"),
        _require_image(Path(dlc_quality["outputs"]["comparison_png"]), name="DLC外部留出对比图"),
    ]

    repaired_reid = reid_final_report is not None
    operational_reid = reid_operational_report is not None
    selected_reid_modes = sum(
        (
            repaired_reid,
            operational_reid,
            reid_aggregate_report is not None or reid_quality_report is not None,
        )
    )
    if selected_reid_modes != 1:
        raise ConfigurationError(
            "ReID必须且只能选择修复最终报告、作者operational报告或旧聚合报告之一"
        )

    if operational_reid:
        reid_quality_path = reid_operational_report.resolve()
        reid_quality = _json(reid_quality_path, name="作者ReID operational报告")
        _require_true(reid_quality, "success", name="作者ReID operational报告")
        _require_true(reid_quality, "quality_passed", name="作者ReID operational报告")
        for key in (
            "operational_baseline",
            "author_released_checkpoint",
            "deployment_state_matches_author_source",
        ):
            _require_true(reid_quality, key, name="作者ReID operational报告")
        if reid_quality.get("trained_in_this_reproduction") is not False:
            raise ConfigurationError("作者ReID operational报告没有明确声明本轮未重新训练")
        if reid_quality.get("evaluation_used_for_training_or_selection") is not False:
            raise ConfigurationError("作者ReID operational评价被用于训练或选模")
        reid_checkpoint = _absolute_path(
            reid_quality.get("deployment_checkpoint"),
            name="作者ReID Linux部署checkpoint",
        )
        reid_evaluation = _absolute_path(
            reid_quality.get("evaluation_summary"),
            name="作者ReID同域公开验证报告",
        )
        reid_eval_payload = _json(reid_evaluation, name="作者ReID同域公开验证报告")
        _require_true(reid_eval_payload, "success", name="作者ReID同域公开验证报告")
        _same_path(
            reid_eval_payload.get("checkpoint"),
            reid_checkpoint,
            name="作者ReID同域评价checkpoint",
        )
        reid_model_record = _absolute_path(
            reid_quality.get("model_record"), name="作者ReID模型来源记录"
        )
        model_record = _json(reid_model_record, name="作者ReID模型来源记录")
        _require_true(model_record, "success", name="作者ReID模型来源记录")
        _require_true(
            model_record,
            "deployment_state_matches_author_source",
            name="作者ReID模型来源记录",
        )
        if model_record.get("trained_in_this_reproduction") is not False:
            raise ConfigurationError("作者ReID模型来源记录错误声明为本轮训练")
        _same_path(
            model_record.get("deployment_checkpoint"),
            reid_checkpoint,
            name="作者ReID模型记录部署checkpoint",
        )
        reid_visuals = [
            _require_image(Path(value), name="作者ReID同域验证图")
            for value in reid_quality.get("output_files", [])
            if Path(value).suffix.lower() in {".png", ".jpg", ".jpeg"}
        ]
        if len(reid_visuals) < 2:
            raise ConfigurationError("作者ReID operational报告至少需要两张真实验证图片")
        reid_root = reid_checkpoint.parent
        reid_training_summary_path = reid_model_record
        reid_provenance_selection_key = "operational_report"
        reid_provenance_selection_path = reid_quality_path
    elif repaired_reid:
        if reid_aggregate_report is not None or reid_quality_report is not None:
            raise ConfigurationError("新ReID最终报告与旧聚合/质量报告参数不能同时提供")
        reid_quality_path = reid_final_report.resolve()
        reid_quality = _json(reid_quality_path, name="ReID修复最终报告")
        _require_true(reid_quality, "success", name="ReID修复最终报告")
        _require_true(reid_quality, "quality_passed", name="ReID修复最终报告")
        if reid_quality.get("cross_session_used_for_selection") is not False:
            raise ConfigurationError("ReID跨会话数据参与选模，拒绝物化最终配置")
        reid_selection_path = _absolute_path(
            reid_quality.get("selection_report"), name="ReID valid-only选模报告"
        )
        reid_selection = _json(reid_selection_path, name="ReID valid-only选模报告")
        _require_true(reid_selection, "success", name="ReID valid-only选模报告")
        _require_true(reid_selection, "quality_passed", name="ReID valid-only选模报告")
        if reid_selection.get("cross_session_used_for_selection") is not False:
            raise ConfigurationError("ReID valid-only报告存在跨会话选模泄漏")
        reid_checkpoint = _absolute_path(
            reid_quality.get("selected_checkpoint"), name="ReID修复选中checkpoint"
        )
        _same_path(
            reid_selection.get("selected_checkpoint"), reid_checkpoint,
            name="ReID最终报告与选模报告checkpoint",
        )
        reid_evaluation = _absolute_path(
            reid_quality.get("candidate_summary"), name="ReID一次性跨会话候选评价"
        )
        reid_eval_payload = _json(reid_evaluation, name="ReID一次性跨会话候选评价")
        _require_true(reid_eval_payload, "success", name="ReID一次性跨会话候选评价")
        _same_path(
            reid_eval_payload.get("checkpoint"), reid_checkpoint,
            name="ReID一次性跨会话评价checkpoint",
        )
        reid_root = reid_checkpoint.parent
        reid_training_summary_path = reid_root / "training_summary.json"
        reid_visuals = []
        for source, label in (
            (reid_selection, "ReID valid-only选模图"),
            (reid_quality, "ReID跨会话门禁图"),
        ):
            for value in source.get("output_files", []):
                path = Path(value)
                if path.suffix.lower() in {".png", ".jpg", ".jpeg"}:
                    reid_visuals.append(_require_image(path, name=label))
        if len(reid_visuals) < 2:
            raise ConfigurationError("ReID修复链缺少选模图和跨会话门禁图")
        reid_provenance_selection_key = "selection_report"
        reid_provenance_selection_path = reid_selection_path
    else:
        if reid_aggregate_report is None or reid_quality_report is None:
            raise ConfigurationError("必须提供ReID修复最终报告，或同时提供旧聚合与质量报告")
        reid_aggregate_path = reid_aggregate_report.resolve()
        reid_aggregate = _json(reid_aggregate_path, name="ReID协议聚合报告")
        _require_true(reid_aggregate, "success", name="ReID协议聚合报告")
        reid_quality_path = reid_quality_report.resolve()
        reid_quality = _json(reid_quality_path, name="ReID质量门禁")
        _require_true(reid_quality, "success", name="ReID质量门禁")
        _require_true(reid_quality, "quality_passed", name="ReID质量门禁")
        _same_path(
            reid_quality.get("aggregate_report"), reid_aggregate_path,
            name="ReID门禁聚合来源",
        )
        records = reid_aggregate.get("records")
        if not isinstance(records, list):
            raise ConfigurationError("ReID聚合报告缺少records")
        matches = [
            item for item in records
            if item.get("name") == "cross_session_50cm_to_20cm"
        ]
        if len(matches) != 1 or matches[0].get("success") is not True:
            raise ConfigurationError(
                "ReID必须有且只有一个成功的cross_session_50cm_to_20cm协议"
            )
        reid_root = _absolute_path(
            matches[0].get("root"), name="ReID跨会话实验根目录", file=False
        )
        reid_checkpoint = _absolute_path(
            str(reid_root / "best_model_state.pt"), name="ReID跨会话最佳checkpoint"
        )
        reid_evaluation = reid_root / "evaluation" / "evaluation_summary.json"
        reid_eval_payload = _json(reid_evaluation, name="ReID跨会话评价")
        _require_true(reid_eval_payload, "success", name="ReID跨会话评价")
        _same_path(
            reid_eval_payload.get("checkpoint"), reid_checkpoint,
            name="ReID评价checkpoint",
        )
        reid_visuals = [
            _require_image(Path(value), name="ReID质量门禁图")
            for value in reid_quality.get("output_files", [])
        ]
        if not reid_visuals:
            raise ConfigurationError("ReID质量门禁没有可读图片")
        reid_provenance_selection_key = "aggregate_report"
        reid_provenance_selection_path = reid_aggregate_path
        reid_training_summary_path = reid_root / "training_summary.json"

    ablation_path = ablation_report.resolve()
    ablation = _json(ablation_path, name="四路3D消融报告")
    _require_true(ablation, "execution_success", name="四路3D消融报告")
    if len(ablation.get("records", [])) != 4:
        raise ConfigurationError("四路3D消融没有完整四组记录")

    coca_dataset_root = coca_dataset_root.resolve()
    coca_annotation = coca_dataset_root / "annotations" / "instances_train_sub.json"
    _absolute_path(str(coca_annotation), name="官方COCA派生SBM-VIS训练标注")
    if coca_dataset_selection_report is None:
        if vistr_external_path is not None:
            raise ConfigurationError("外部VisTR test模式必须同时提供Python COCA选择报告")
        dataset_bridge = {
            "type": "author_released_coca_derived_sbm_vis",
            "dataset_root": str(coca_dataset_root),
            "annotation": _fingerprint(coca_annotation),
            "generated_from_selected_yolact_in_this_run": False,
            "note": "公开SBM-VIS是作者发布的COCA派生训练集；本轮YOLACT复现独立验收，不能伪称二者是现场生成关系。",
        }
    else:
        if vistr_external_path is None:
            raise ConfigurationError("Python COCA桥接必须提供独立VisTR外部test门禁")
        coca_selection_path = coca_dataset_selection_report.resolve()
        coca_selection = _json(coca_selection_path, name="Python COCA选择报告")
        _require_true(coca_selection, "success", name="Python COCA选择报告")
        if (
            coca_selection.get("selection_split") != "train"
            or coca_selection.get("valid_used_for_selection") is not False
            or coca_selection.get("test_used_for_selection") is not False
        ):
            raise ConfigurationError("Python COCA候选选择使用了valid/test")
        _same_path(
            coca_selection.get("selected_dataset_root"), coca_dataset_root,
            name="Python COCA选中数据根",
        )
        coca_summary_path = coca_dataset_root / "coca_summary.json"
        coca_summary = _json(coca_summary_path, name="Python COCA生成摘要")
        _require_true(coca_summary, "success", name="Python COCA生成摘要")
        source_manifest = _absolute_path(
            coca_summary.get("manifest"), name="Python COCA源manifest"
        )
        if coca_summary.get("manifest_sha256") != _sha256(source_manifest):
            raise ConfigurationError("Python COCA源manifest SHA-256不一致")
        source_payload = _json(source_manifest, name="Python COCA源manifest")
        source_provenance = source_payload.get("provenance", {})
        _same_path(
            source_provenance.get("selection_report"), yolact_path,
            name="Python COCA源YOLACT选模报告",
        )
        _same_path(
            source_provenance.get("selected_checkpoint"), yolact_checkpoint,
            name="Python COCA源YOLACT checkpoint",
        )
        dataset_bridge = {
            "type": "python_yolact_derived_coca",
            "dataset_root": str(coca_dataset_root),
            "annotation": _fingerprint(coca_annotation),
            "generated_from_selected_yolact_in_this_run": True,
            "selection_report": _fingerprint(coca_selection_path),
            "generation_summary": _fingerprint(coca_summary_path),
            "source_manifest": _fingerprint(source_manifest),
            "note": "数据由本轮选中YOLACT生成源mask，经Linux Python COCA合成；COCA候选仅用train统计选择，VisTR选模后才运行作者公开test。",
        }

    raw = yaml.safe_load(template_config.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or raw.get("schema_version") != 1:
        raise ConfigurationError(f"模板配置无效: {template_config}")
    final = copy.deepcopy(raw)
    final["project"] = {
        "name": project_name,
        "output_dir": str(output_root),
        "cache_dir": str(cache_root),
        "resume": True,
    }
    final["pipeline"] = {"stages": list(FINAL_STAGES)}
    final["dataset"]["output_stem"] = output_stem
    final["visualization"]["enabled"] = True
    final["visualization"]["required"] = True
    final["models"]["segmentation"] = {
        "backend": "vistr",
        "checkpoint": str(vistr_checkpoint),
    }
    final["models"]["pose"] = {
        "backend": "deeplabcut_tensorflow",
        "checkpoint_prefix": str(dlc_prefix),
    }
    final["models"]["identity"] = {
        "backend": "efficientnet_b4",
        "checkpoint": str(reid_checkpoint),
    }
    final["inference"]["device"] = device
    final["inference"]["batch_size"] = 1
    final["inference"]["identity_batch_size"] = 64
    final["inference"]["triangulation_mode"] = "robust_subset"
    final["quality"] = dict(STRICT_QUALITY)
    final["training"] = {"enabled": False}
    final.pop("inputs", None)
    final["selected_model_provenance"] = str(provenance_output)

    # 来源清单同时记录报告和真正加载的权重哈希。YOLACT没有被错误写成最终VisTR后端；
    # COCA桥接也明确说明是作者公开数据，而不是本轮训练现场生成的数据。
    provenance: dict[str, Any] = {
        "schema_version": 1,
        "success": True,
        "configuration": str(output_config),
        "project_output_root": str(output_root),
        "quality_policy": dict(STRICT_QUALITY),
        "final_stages": list(FINAL_STAGES),
        "dataset_bridge": dataset_bridge,
        "yolact_reproduction_branch": {
            "used_as_final_segmentation_backend": False,
            "selection_report": _fingerprint(yolact_path),
            "selected_checkpoint": _fingerprint(yolact_checkpoint),
            "training_summary": _fingerprint(yolact_checkpoint.parent / "training_summary.json"),
            "valid_evaluation": _fingerprint(yolact_valid),
            "test_evaluation": _fingerprint(yolact_test),
            "visuals": yolact_visuals,
        },
        "segmentation": {
            "backend": "vistr",
            "selection_report": _fingerprint(vistr_path),
            "selected_checkpoint": _fingerprint(vistr_checkpoint),
            "training_summary": _fingerprint(vistr_checkpoint.parent / "training_summary.json"),
            "valid_evaluation": _fingerprint(vistr_valid),
            "test_evaluation": _fingerprint(vistr_test),
            "visuals": vistr_visuals,
        },
        "pose": {
            "backend": "deeplabcut_tensorflow",
            "selection_report": _fingerprint(dlc_selection_path),
            "quality_report": _fingerprint(dlc_quality_path),
            "selected_checkpoint_prefix": str(dlc_prefix),
            "checkpoint_files": dlc_checkpoint_files,
            "training_summary": _fingerprint(Path(dlc_selection["config"]).resolve().parent / "sbea_dlc_training_summary.json"),
            "external_holdout_evaluation": _fingerprint(dlc_candidate),
            "author_external_holdout_evaluation": _fingerprint(Path(dlc_quality["author_summary"])),
            "visuals": dlc_visuals,
        },
        "identity": {
            "backend": "efficientnet_b4",
            "selection_protocol": (
                "author_released_50cm_same_domain_validation_operational_baseline"
                if operational_reid
                else (
                    "50cm_temporal_valid_then_one_shot_20cm_cross_session"
                    if repaired_reid
                    else "cross_session_50cm_to_20cm"
                )
            ),
            "trained_in_this_reproduction": not operational_reid,
            reid_provenance_selection_key: _fingerprint(reid_provenance_selection_path),
            "quality_report": _fingerprint(reid_quality_path),
            "selected_checkpoint": _fingerprint(reid_checkpoint),
            "training_summary": _fingerprint(reid_training_summary_path),
            "validation_evaluation": _fingerprint(reid_evaluation),
            "visuals": reid_visuals,
        },
        "diagnostic_ablation": {
            "selection_gate": False,
            "report": _fingerprint(ablation_path),
            "execution_success": True,
            "all_combinations_quality_passed": ablation.get("quality_passed") is True,
            "note": "该2x2消融用于定位第一轮候选误差，不把失败组合改写成成功，也不代替最终选中模型端到端门禁。",
        },
    }
    if vistr_external_path is not None:
        provenance["segmentation"]["external_test_report"] = _fingerprint(
            vistr_external_path
        )

    yaml_text = yaml.safe_dump(final, sort_keys=False, allow_unicode=True)
    provenance_text = json.dumps(provenance, ensure_ascii=False, indent=2) + "\n"
    # 先同时预检两个目标，再用临时YAML跑完整配置校验。这样视频、标定或模型缺失时不会
    # 在最终路径留下“看似存在但其实未通过”的半套配置/来源文件。
    _check_output_compatibility(output_config, yaml_text, force=force)
    _check_output_compatibility(provenance_output, provenance_text, force=force)
    validation_path = output_config.with_name(output_config.name + ".validation.tmp.yaml")
    validation_path.parent.mkdir(parents=True, exist_ok=True)
    validation_path.write_text(yaml_text, encoding="utf-8")
    try:
        load_config(validation_path, check_inputs=validate_config_inputs)
    finally:
        validation_path.unlink(missing_ok=True)
    _atomic_text(provenance_output, provenance_text, force=force)
    _atomic_text(output_config, yaml_text, force=force)
    return provenance
