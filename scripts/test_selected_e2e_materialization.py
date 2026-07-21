#!/usr/bin/env python3
"""纯文件回归：最终配置只接受通过门禁且来源一致的模型。"""

from __future__ import annotations

import json
import hashlib
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import yaml


REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from sbea_linux.config import ConfigurationError
from sbea_linux.config_tools import materialize_selected_e2e, verify_selected_provenance


def write_json(path: Path, value: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def write_file(path: Path, value: bytes = b"non-empty-test-artifact") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(value)
    return path


def write_image(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    # 渐变而非全常量，确保“人可读产物”检查不会被空白占位图蒙混过去。
    image = np.zeros((80, 120, 3), dtype=np.uint8)
    image[:, :, 0] = np.arange(120, dtype=np.uint8)[None, :]
    image[:, :, 1] = np.arange(80, dtype=np.uint8)[:, None]
    image[:, :, 2] = 170
    if not cv2.imwrite(str(path), image):
        raise RuntimeError(f"测试图片写入失败: {path}")
    return path


def build_fixture(root: Path) -> dict[str, Path]:
    # YOLACT：valid选优后才有一次test，评价checkpoint必须与选中的文件一致。
    yolact_model = write_file(root / "yolact_training" / "checkpoint_iteration_0010000.pth")
    write_json(yolact_model.parent / "training_summary.json", {"success": True})
    yolact_selection = root / "yolact_selection"
    y_valid = write_json(
        yolact_selection / "valid" / "iteration_010000" / "evaluation_summary.json",
        {"success": True, "checkpoint": str(yolact_model)},
    )
    y_test = write_json(
        yolact_selection / "test" / "selected_candidate" / "evaluation_summary.json",
        {"success": True, "checkpoint": str(yolact_model)},
    )
    write_image(yolact_selection / "valid_selection.png")
    write_image(yolact_selection / "selected_valid_montage.jpg")
    yolact_report = write_json(
        yolact_selection / "selection_report.json",
        {
            "success": True,
            "quality_passed": True,
            "test_evaluation_performed": True,
            "selected_iteration": 10000,
            "selected_checkpoint": str(yolact_model),
        },
    )

    # VisTR：使用epoch命名断点及相同断点的valid/test结果。
    vistr_model = write_file(root / "vistr_training" / "checkpoint_epoch_0012.pth")
    write_json(vistr_model.parent / "training_summary.json", {"success": True})
    vistr_selection = root / "vistr_selection"
    v_valid = write_json(
        vistr_selection / "valid" / "epoch_0012" / "evaluation_summary.json",
        {"success": True, "split": "valid", "checkpoint": str(vistr_model)},
    )
    v_test = write_json(
        vistr_selection / "test" / "selected_candidate" / "evaluation_summary.json",
        {"success": True, "split": "test", "checkpoint": str(vistr_model)},
    )
    write_image(vistr_selection / "valid_selection.png")
    write_image(vistr_selection / "selected_valid_montage.jpg")
    vistr_report = write_json(
        vistr_selection / "selection_report.json",
        {
            "success": True,
            "quality_passed": True,
            "test_evaluation_performed": True,
            "selected_epoch": 12,
            "selected_checkpoint": str(vistr_model),
        },
    )

    # DLC：训练相机内部选优，camera4只用于选完后的外部比较。
    dlc_project = root / "dlc_project"
    dlc_config = write_file(dlc_project / "config.yaml", b"snapshotindex: 0\n")
    write_json(dlc_project / "sbea_dlc_training_summary.json", {"success": True})
    dlc_prefix = dlc_project / "dlc-models" / "iteration-0" / "model" / "train" / "snapshot-100"
    for suffix in (".index", ".meta", ".data-00000-of-00001"):
        write_file(Path(str(dlc_prefix) + suffix))
    dlc_selection_root = root / "dlc_selection"
    dlc_selection_png = write_image(dlc_selection_root / "dlc_snapshot_selection.png")
    dlc_selection_report = write_json(
        dlc_selection_root / "selection_summary.json",
        {
            "success": True,
            "external_holdout_used_for_selection": False,
            "selected_checkpoint_prefix": str(dlc_prefix),
            "config": str(dlc_config),
            "outputs": {"selection_png": str(dlc_selection_png)},
        },
    )
    candidate = write_json(
        root / "dlc_evaluation" / "candidate.json",
        {
            "evaluation_completed": True,
            "checkpoint_prefix": str(dlc_prefix),
            "metrics": {"mean_error_px": 5.0},
        },
    )
    author = write_json(
        root / "dlc_evaluation" / "author.json",
        {"evaluation_completed": True, "checkpoint_prefix": str(root / "author_dlc")},
    )
    dlc_comparison_png = write_image(root / "dlc_quality" / "comparison.png")
    dlc_quality_report = write_json(
        root / "dlc_quality" / "comparison_summary.json",
        {
            "quality_passed": True,
            "candidate_summary": str(candidate),
            "author_summary": str(author),
            "outputs": {"comparison_png": str(dlc_comparison_png)},
        },
    )

    # ReID：最终推理只采用跨会话验证协议选出的best模型。
    reid_root = root / "reid" / "cross_session_50cm_to_20cm"
    reid_model = write_file(reid_root / "best_model_state.pt")
    write_json(reid_root / "training_summary.json", {"success": True})
    reid_evaluation = write_json(
        reid_root / "evaluation" / "evaluation_summary.json",
        {"success": True, "checkpoint": str(reid_model)},
    )
    reid_aggregate = write_json(
        root / "reid" / "aggregate" / "reid_protocol_report.json",
        {
            "success": True,
            "records": [
                {
                    "name": "cross_session_50cm_to_20cm",
                    "success": True,
                    "root": str(reid_root),
                }
            ],
        },
    )
    reid_quality_png = write_image(root / "reid" / "quality" / "quality.png")
    reid_quality = write_json(
        root / "reid" / "quality" / "quality.json",
        {
            "success": True,
            "quality_passed": True,
            "aggregate_report": str(reid_aggregate),
            "output_files": [str(reid_quality_png)],
        },
    )
    reid_selection_png = write_image(root / "reid" / "repair" / "selection.png")
    reid_selection = write_json(
        root / "reid" / "repair" / "selection_report.json",
        {
            "success": True,
            "quality_passed": True,
            "test_used_for_selection": False,
            "cross_session_used_for_selection": False,
            "selected_checkpoint": str(reid_model),
            "output_files": [str(reid_selection_png)],
        },
    )
    reid_final_png = write_image(root / "reid" / "repair" / "final_gate.png")
    reid_final = write_json(
        root / "reid" / "repair" / "reid_repair_final_report.json",
        {
            "success": True,
            "quality_passed": True,
            "cross_session_used_for_selection": False,
            "selection_report": str(reid_selection),
            "selected_checkpoint": str(reid_model),
            "candidate_summary": str(reid_evaluation),
            "output_files": [str(reid_final_png)],
        },
    )
    author_model_record = write_json(
        root / "reid" / "author_operational" / "author_reid_model_record.json",
        {
            "success": True,
            "initialization_mode": "author_released_checkpoint",
            "trained_in_this_reproduction": False,
            "deployment_checkpoint": str(reid_model),
            "deployment_state_matches_author_source": True,
        },
    )
    author_operational = write_json(
        root / "reid" / "author_operational" / "author_reid_operational_report.json",
        {
            "success": True,
            "quality_passed": True,
            "operational_baseline": True,
            "author_released_checkpoint": True,
            "trained_in_this_reproduction": False,
            "evaluation_used_for_training_or_selection": False,
            "deployment_state_matches_author_source": True,
            "deployment_checkpoint": str(reid_model),
            "evaluation_summary": str(reid_evaluation),
            "model_record": str(author_model_record),
            "output_files": [str(reid_selection_png), str(reid_final_png)],
        },
    )

    ablation_report = write_json(
        root / "ablation" / "four_way_reconstruction_report.json",
        {
            "success": False,
            "execution_success": True,
            "quality_passed": False,
            "records": [{"name": f"combination-{index}"} for index in range(4)],
        },
    )
    coca_root = root / "coca_public"
    write_json(coca_root / "annotations" / "instances_train_sub.json", {"videos": []})
    return {
        "yolact_report": yolact_report,
        "yolact_valid": y_valid,
        "yolact_test": y_test,
        "vistr_report": vistr_report,
        "vistr_valid": v_valid,
        "vistr_test": v_test,
        "dlc_selection": dlc_selection_report,
        "dlc_quality": dlc_quality_report,
        "reid_aggregate": reid_aggregate,
        "reid_quality": reid_quality,
        "reid_final": reid_final,
        "reid_operational": author_operational,
        "reid_evaluation": reid_evaluation,
        "ablation": ablation_report,
        "coca_root": coca_root,
    }


def sha256(path: Path) -> str:
    """计算测试证据的内容指纹，模拟正式外部test报告。"""

    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def build_python_coca_bridge(root: Path, fixture: dict[str, Path]) -> dict[str, Path]:
    """把基础夹具扩展为YOLACT -> Python COCA -> VisTR外部test证据链。"""

    vistr_report = fixture["vistr_report"]
    vistr_payload = json.loads(vistr_report.read_text(encoding="utf-8"))
    vistr_payload["test_evaluation_performed"] = False
    write_json(vistr_report, vistr_payload)
    candidate = fixture["vistr_test"]
    author_checkpoint = write_file(root / "author_vistr" / "checkpoint0014.pth")
    author = write_json(
        root / "vistr_external" / "author" / "evaluation_summary.json",
        {"success": True, "split": "test", "checkpoint": str(author_checkpoint)},
    )
    external_root = root / "vistr_external" / "quality_gate"
    comparison = write_image(external_root / "vistr_external_test_comparison.png")
    external = write_json(
        external_root / "vistr_external_test_report.json",
        {
            "success": True,
            "quality_passed": True,
            "test_used_for_selection": False,
            "external_test_performed_after_valid_selection": True,
            "selection_report": str(vistr_report),
            "selection_report_sha256": sha256(vistr_report),
            "candidate_summary": str(candidate),
            "candidate_summary_sha256": sha256(candidate),
            "author_summary": str(author),
            "author_summary_sha256": sha256(author),
            "output_files": [str(comparison)],
        },
    )

    yolact_payload = json.loads(fixture["yolact_report"].read_text(encoding="utf-8"))
    source_manifest = write_json(
        root / "python_coca_source" / "coca_source_manifest.json",
        {
            "version": 1,
            "provenance": {
                "selection_report": str(fixture["yolact_report"]),
                "selected_checkpoint": yolact_payload["selected_checkpoint"],
            },
            "sources": [],
        },
    )
    coca_root = fixture["coca_root"]
    write_json(
        coca_root / "coca_summary.json",
        {
            "success": True,
            "manifest": str(source_manifest),
            "manifest_sha256": sha256(source_manifest),
        },
    )
    coca_selection = write_json(
        root / "python_coca_selection" / "coca_dataset_selection_report.json",
        {
            "success": True,
            "selection_split": "train",
            "valid_used_for_selection": False,
            "test_used_for_selection": False,
            "selected_dataset_root": str(coca_root),
        },
    )
    return {
        "vistr_external": external,
        "coca_selection": coca_selection,
        "source_manifest": source_manifest,
    }


def materialize(root: Path, fixture: dict[str, Path], suffix: str = "ok") -> tuple[Path, Path]:
    output_config = root / f"selected_{suffix}.yaml"
    provenance = root / f"selected_{suffix}.json"
    materialize_selected_e2e(
        template_config=REPO / "configs" / "official_full_from_initial_e2e.yaml",
        output_config=output_config,
        provenance_output=provenance,
        project_name=f"selected-{suffix}",
        output_root=root / f"output-{suffix}",
        cache_root=root / f"cache-{suffix}",
        output_stem=f"rec11-selected-{suffix}",
        yolact_selection_report=fixture["yolact_report"],
        vistr_selection_report=fixture["vistr_report"],
        dlc_selection_report=fixture["dlc_selection"],
        dlc_quality_report=fixture["dlc_quality"],
        reid_aggregate_report=fixture["reid_aggregate"],
        reid_quality_report=fixture["reid_quality"],
        ablation_report=fixture["ablation"],
        coca_dataset_root=fixture["coca_root"],
        validate_config_inputs=False,
    )
    return output_config, provenance


def materialize_repaired(
    root: Path, fixture: dict[str, Path], suffix: str = "repaired"
) -> tuple[Path, Path]:
    output_config = root / f"selected_{suffix}.yaml"
    provenance = root / f"selected_{suffix}.json"
    materialize_selected_e2e(
        template_config=REPO / "configs" / "official_full_from_initial_e2e.yaml",
        output_config=output_config,
        provenance_output=provenance,
        project_name=f"selected-{suffix}",
        output_root=root / f"output-{suffix}",
        cache_root=root / f"cache-{suffix}",
        output_stem=f"rec11-selected-{suffix}",
        yolact_selection_report=fixture["yolact_report"],
        vistr_selection_report=fixture["vistr_report"],
        dlc_selection_report=fixture["dlc_selection"],
        dlc_quality_report=fixture["dlc_quality"],
        reid_final_report=fixture["reid_final"],
        ablation_report=fixture["ablation"],
        coca_dataset_root=fixture["coca_root"],
        validate_config_inputs=False,
    )
    return output_config, provenance


def materialize_operational(
    root: Path, fixture: dict[str, Path], suffix: str = "author-operational"
) -> tuple[Path, Path]:
    output_config = root / f"selected_{suffix}.yaml"
    provenance = root / f"selected_{suffix}.json"
    materialize_selected_e2e(
        template_config=REPO / "configs" / "official_full_from_initial_e2e.yaml",
        output_config=output_config,
        provenance_output=provenance,
        project_name=f"selected-{suffix}",
        output_root=root / f"output-{suffix}",
        cache_root=root / f"cache-{suffix}",
        output_stem=f"rec11-selected-{suffix}",
        yolact_selection_report=fixture["yolact_report"],
        vistr_selection_report=fixture["vistr_report"],
        dlc_selection_report=fixture["dlc_selection"],
        dlc_quality_report=fixture["dlc_quality"],
        reid_operational_report=fixture["reid_operational"],
        ablation_report=fixture["ablation"],
        coca_dataset_root=fixture["coca_root"],
        validate_config_inputs=False,
    )
    return output_config, provenance


def materialize_python_coca(
    root: Path,
    fixture: dict[str, Path],
    bridge: dict[str, Path],
    suffix: str = "python-coca",
) -> tuple[Path, Path]:
    output_config = root / f"selected_{suffix}.yaml"
    provenance = root / f"selected_{suffix}.json"
    materialize_selected_e2e(
        template_config=REPO / "configs" / "official_full_from_initial_e2e.yaml",
        output_config=output_config,
        provenance_output=provenance,
        project_name=f"selected-{suffix}",
        output_root=root / f"output-{suffix}",
        cache_root=root / f"cache-{suffix}",
        output_stem=f"rec11-selected-{suffix}",
        yolact_selection_report=fixture["yolact_report"],
        vistr_selection_report=fixture["vistr_report"],
        vistr_external_test_report=bridge["vistr_external"],
        dlc_selection_report=fixture["dlc_selection"],
        dlc_quality_report=fixture["dlc_quality"],
        reid_final_report=fixture["reid_final"],
        ablation_report=fixture["ablation"],
        coca_dataset_root=fixture["coca_root"],
        coca_dataset_selection_report=bridge["coca_selection"],
        validate_config_inputs=False,
    )
    return output_config, provenance


def expect_rejected(root: Path, fixture: dict[str, Path], key: str, field: str, value: object) -> None:
    path = fixture[key]
    payload = json.loads(path.read_text(encoding="utf-8"))
    old = payload.get(field)
    payload[field] = value
    write_json(path, payload)
    try:
        materialize(root, fixture, suffix=f"reject-{key}-{field}")
    except ConfigurationError:
        pass
    else:
        raise AssertionError(f"错误门禁未被拒绝: {key}.{field}={value!r}")
    payload[field] = old
    write_json(path, payload)


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="sbea-selected-e2e-") as directory:
        root = Path(directory).resolve()
        fixture = build_fixture(root)
        config_path, provenance_path = materialize(root, fixture)
        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
        assert config["pipeline"]["stages"][-1] == "behavior_consensus"
        assert len(config["behavior"]["consensus"]["seeds"]) == 15
        assert (
            config["behavior"]["map"]["random_seed"]
            in config["behavior"]["consensus"]["seeds"]
        )
        assert config["training"] == {"enabled": False}
        assert config["quality"]["fail_on_threshold"] is True
        assert config["quality"]["max_nan_fraction"] == 0.0
        assert config["models"]["segmentation"]["backend"] == "vistr"
        assert provenance["yolact_reproduction_branch"]["used_as_final_segmentation_backend"] is False
        assert provenance["dataset_bridge"]["generated_from_selected_yolact_in_this_run"] is False
        assert provenance["diagnostic_ablation"]["all_combinations_quality_passed"] is False
        assert verify_selected_provenance(raw_config=config, config_path=config_path) is not None

        repaired_config_path, repaired_provenance_path = materialize_repaired(root, fixture)
        repaired_config = yaml.safe_load(
            repaired_config_path.read_text(encoding="utf-8")
        )
        repaired_provenance = json.loads(
            repaired_provenance_path.read_text(encoding="utf-8")
        )
        assert "selection_report" in repaired_provenance["identity"]
        assert "aggregate_report" not in repaired_provenance["identity"]
        assert (
            repaired_provenance["identity"]["selection_protocol"]
            == "50cm_temporal_valid_then_one_shot_20cm_cross_session"
        )
        assert verify_selected_provenance(
            raw_config=repaired_config, config_path=repaired_config_path
        ) is not None

        operational_config_path, operational_provenance_path = materialize_operational(
            root, fixture
        )
        operational_config = yaml.safe_load(
            operational_config_path.read_text(encoding="utf-8")
        )
        operational_provenance = json.loads(
            operational_provenance_path.read_text(encoding="utf-8")
        )
        assert operational_provenance["identity"]["trained_in_this_reproduction"] is False
        assert operational_provenance["identity"]["selection_protocol"] == (
            "author_released_50cm_same_domain_validation_operational_baseline"
        )
        assert "operational_report" in operational_provenance["identity"]
        assert verify_selected_provenance(
            raw_config=operational_config, config_path=operational_config_path
        ) is not None
        operational_payload = json.loads(
            fixture["reid_operational"].read_text(encoding="utf-8")
        )
        operational_payload["trained_in_this_reproduction"] = True
        write_json(fixture["reid_operational"], operational_payload)
        try:
            materialize_operational(root, fixture, suffix="reject-author-as-retrained")
        except ConfigurationError:
            pass
        else:
            raise AssertionError("作者公开checkpoint被错误伪装成本轮重训模型")
        operational_payload["trained_in_this_reproduction"] = False
        write_json(fixture["reid_operational"], operational_payload)

        generated_fixture = build_fixture(root / "generated")
        bridge = build_python_coca_bridge(root / "generated", generated_fixture)
        generated_config_path, generated_provenance_path = materialize_python_coca(
            root / "generated", generated_fixture, bridge
        )
        generated_config = yaml.safe_load(
            generated_config_path.read_text(encoding="utf-8")
        )
        generated_provenance = json.loads(
            generated_provenance_path.read_text(encoding="utf-8")
        )
        assert generated_provenance["dataset_bridge"][
            "generated_from_selected_yolact_in_this_run"
        ] is True
        assert "external_test_report" in generated_provenance["segmentation"]
        assert verify_selected_provenance(
            raw_config=generated_config, config_path=generated_config_path
        ) is not None

        external_payload = json.loads(
            bridge["vistr_external"].read_text(encoding="utf-8")
        )
        external_payload["test_used_for_selection"] = True
        write_json(bridge["vistr_external"], external_payload)
        try:
            materialize_python_coca(
                root / "generated", generated_fixture, bridge,
                suffix="reject-test-leak",
            )
        except ConfigurationError:
            pass
        else:
            raise AssertionError("物化器接受了使用外部test选模的Python COCA分支")
        external_payload["test_used_for_selection"] = False
        write_json(bridge["vistr_external"], external_payload)

        # 物化后模型若被同路径覆盖，最终审计必须靠SHA拒绝，不能只看文件仍然存在。
        vistr_checkpoint = Path(provenance["segmentation"]["selected_checkpoint"]["path"])
        original = vistr_checkpoint.read_bytes()
        vistr_checkpoint.write_bytes(original + b"tampered")
        try:
            verify_selected_provenance(raw_config=config, config_path=config_path)
        except ConfigurationError:
            pass
        else:
            raise AssertionError("最终审计没有拒绝被覆盖的VisTR checkpoint")
        vistr_checkpoint.write_bytes(original)

        expect_rejected(root, fixture, "yolact_report", "quality_passed", False)
        expect_rejected(
            root, fixture, "dlc_selection", "external_holdout_used_for_selection", True
        )
        expect_rejected(root, fixture, "reid_quality", "quality_passed", False)
        repaired_payload = json.loads(fixture["reid_final"].read_text(encoding="utf-8"))
        repaired_payload["cross_session_used_for_selection"] = True
        write_json(fixture["reid_final"], repaired_payload)
        try:
            materialize_repaired(root, fixture, suffix="reject-reid-leak")
        except ConfigurationError:
            pass
        else:
            raise AssertionError("物化器接受了使用跨会话数据选模的ReID报告")
        repaired_payload["cross_session_used_for_selection"] = False
        write_json(fixture["reid_final"], repaired_payload)

        config_path.write_text(
            config_path.read_text(encoding="utf-8") + "# user-modified\n", encoding="utf-8"
        )
        try:
            materialize(root, fixture)
        except ConfigurationError:
            pass
        else:
            raise AssertionError("物化器覆盖了内容不同的已有最终配置")
    print(
        "selected E2E materialization tests passed: "
        "positive=4 gate_rejected=6 tamper_rejected=1 overwrite_rejected=1"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
