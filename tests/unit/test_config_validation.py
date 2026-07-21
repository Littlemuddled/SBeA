#!/usr/bin/env python3
"""Regression checks for strict configuration-key validation."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from sbea.config import ConfigurationError, load_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", type=Path,
        default=ROOT / "configs" / "custom_dataset.example.yaml",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    load_config(args.config, check_inputs=False)
    payload = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    payload["identity"]["temporal_candidate_limit"] = 128
    with tempfile.TemporaryDirectory(prefix="sbea-config-validation-") as temporary:
        changed = Path(temporary) / "unknown_identity_key.yaml"
        changed.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
        try:
            load_config(changed, check_inputs=False)
        except ConfigurationError as error:
            message = str(error)
        else:
            raise AssertionError("Unknown identity key was silently accepted")
    expected = "Unknown identity keys: temporal_candidate_limit"
    if message != expected:
        raise AssertionError(f"Unexpected validation message: {message!r}")

    # 可视化已经成为阶段完成契约，配置层必须在模型启动前拒绝自相矛盾或
    # 拼写错误的设置，不能等跑完几小时后才发现没有任何可读输出。
    visualization_cases = [
        (
            {"enabled": False, "required": True},
            "visualization.required=true requires visualization.enabled=true",
        ),
        (
            {"enabled": True, "required": True, "max_video_frames": 0},
            "visualization.max_video_frames must be positive",
        ),
        (
            {"enabled": True, "required": True, "preview_frames": 30},
            "Unknown visualization keys: preview_frames",
        ),
    ]
    for index, (visualization, expected_error) in enumerate(visualization_cases):
        invalid = yaml.safe_load(args.config.read_text(encoding="utf-8"))
        invalid["visualization"] = visualization
        with tempfile.TemporaryDirectory(prefix="sbea-visual-config-") as temporary:
            path = Path(temporary) / f"invalid_visualization_{index}.yaml"
            path.write_text(yaml.safe_dump(invalid, sort_keys=False), encoding="utf-8")
            try:
                load_config(path, check_inputs=False)
            except ConfigurationError as error:
                actual_error = str(error)
            else:
                raise AssertionError(f"Invalid visualization case {index} was accepted")
        if actual_error != expected_error:
            raise AssertionError(
                f"Visualization case {index}: {actual_error!r} != {expected_error!r}"
            )

    # 正式训练可持续数小时到数天，关键超参数必须在GPU进程启动前完成严格校验。
    training_cases = [
        ("vistr", "learning_rate", 0, "training.vistr.learning_rate must be finite and positive"),
        (
            "vistr", "backbone_learning_rate", float("inf"),
            "training.vistr.backbone_learning_rate must be finite and positive",
        ),
        ("reid", "learning_rate", -1e-4, "training.reid.learning_rate must be finite and positive"),
        (
            "reid", "backbone_learning_rate", 0,
            "training.reid.backbone_learning_rate must be finite and positive",
        ),
        (
            "reid", "weight_decay", -1e-5,
            "training.reid.weight_decay must be finite and non-negative",
        ),
        (
            "reid", "label_smoothing", 1.0,
            "training.reid.label_smoothing must be in [0, 1)",
        ),
        ("reid", "horizontal_flip", "false", "training.reid.horizontal_flip must be boolean"),
    ]
    for index, (section, key, value, expected_error) in enumerate(training_cases):
        invalid = yaml.safe_load(args.config.read_text(encoding="utf-8"))
        invalid["training"]["enabled"] = True
        invalid["training"][section][key] = value
        with tempfile.TemporaryDirectory(prefix="sbea-training-config-") as temporary:
            path = Path(temporary) / f"invalid_training_{index}.yaml"
            path.write_text(yaml.safe_dump(invalid, sort_keys=False), encoding="utf-8")
            try:
                load_config(path, check_inputs=False)
            except ConfigurationError as error:
                actual_error = str(error)
            else:
                raise AssertionError(f"Invalid training case {index} was accepted")
        if actual_error != expected_error:
            raise AssertionError(
                f"Training case {index}: {actual_error!r} != {expected_error!r}"
            )

    # 正式COCA必须由完整会话manifest定义split，不能把同一连续视频的相邻clip随机拆分。
    coca_base = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    coca_base["training"]["enabled"] = True
    with tempfile.TemporaryDirectory(prefix="sbea-coca-config-") as temporary:
        temporary_root = Path(temporary)
        valid_coca_path = temporary_root / "valid_coca.yaml"
        valid_coca_path.write_text(
            yaml.safe_dump(coca_base, sort_keys=False), encoding="utf-8"
        )
        load_config(
            valid_coca_path,
            check_inputs=False,
            configured_stages_override=["coca_dataset"],
        )

        coca_cases = []
        invalid_single_video_multi = yaml.safe_load(
            yaml.safe_dump(coca_base, sort_keys=False)
        )
        invalid_single_video_multi["training"]["coca"]["source_manifest"] = None
        invalid_single_video_multi["training"]["coca"]["clip_count"] = 3
        invalid_single_video_multi["training"]["coca"]["clip_length"] = 9
        invalid_single_video_multi["training"]["coca"]["clip_stride"] = 9
        coca_cases.append(
            (
                invalid_single_video_multi,
                "Formal multi-clip COCA requires training.coca.source_manifest",
            )
        )
        conflicting_coca = yaml.safe_load(yaml.safe_dump(coca_base, sort_keys=False))
        conflicting_coca["training"]["coca"]["segmentation_json"] = "/tmp/masks.json"
        coca_cases.append(
            (
                conflicting_coca,
                "training.coca segmentation_json and source_manifest are mutually exclusive",
            )
        )
        relative_manifest = yaml.safe_load(yaml.safe_dump(coca_base, sort_keys=False))
        relative_manifest["training"]["coca"]["source_manifest"] = "coca_sources.json"
        coca_cases.append(
            (
                relative_manifest,
                "training.coca.source_manifest must be an absolute path",
            )
        )
        invalid_background_count = yaml.safe_load(
            yaml.safe_dump(coca_base, sort_keys=False)
        )
        invalid_background_count["training"]["coca"]["background_sample_count"] = 2
        coca_cases.append(
            (
                invalid_background_count,
                "training.coca.background_sample_count must be at least three",
            )
        )
        zero_visible_fraction = yaml.safe_load(
            yaml.safe_dump(coca_base, sort_keys=False)
        )
        zero_visible_fraction["training"]["coca"]["minimum_visible_mask_fraction"] = 0
        coca_cases.append(
            (
                zero_visible_fraction,
                "Formal manifest COCA requires a positive minimum_visible_mask_fraction",
            )
        )
        invalid_trajectory_attempts = yaml.safe_load(
            yaml.safe_dump(coca_base, sort_keys=False)
        )
        invalid_trajectory_attempts["training"]["coca"][
            "maximum_trajectory_attempts"
        ] = 0
        coca_cases.append(
            (
                invalid_trajectory_attempts,
                "training.coca.maximum_trajectory_attempts must be positive",
            )
        )
        for index, (invalid, expected_fragment) in enumerate(coca_cases):
            invalid_path = temporary_root / f"invalid_coca_{index}.yaml"
            invalid_path.write_text(
                yaml.safe_dump(invalid, sort_keys=False), encoding="utf-8"
            )
            try:
                load_config(
                    invalid_path,
                    check_inputs=False,
                    configured_stages_override=["coca_dataset"],
                )
            except ConfigurationError as error:
                coca_error = str(error)
            else:
                raise AssertionError(f"Invalid COCA config case {index} was accepted")
            if expected_fragment not in coca_error:
                raise AssertionError(
                    f"COCA config case {index}: {coca_error!r} does not contain "
                    f"{expected_fragment!r}"
                )

    # CLI的--stages必须参与配置校验。若仍按YAML默认推理阶段加载，下面互斥的
    # ImageNet和全随机初始化会被错误放行，直到真正启动训练才失败。
    conflicting = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    conflicting["training"]["enabled"] = True
    conflicting["training"]["reid"]["random_model_initialization"] = True
    with tempfile.TemporaryDirectory(prefix="sbea-stage-override-config-") as temporary:
        path = Path(temporary) / "conflicting_reid_initialization.yaml"
        path.write_text(yaml.safe_dump(conflicting, sort_keys=False), encoding="utf-8")
        try:
            load_config(
                path,
                check_inputs=False,
                configured_stages_override=["reid_train"],
            )
        except ConfigurationError as error:
            override_error = str(error)
        else:
            raise AssertionError("Stage override did not activate ReID initialization validation")
    expected_override_error = (
        "training.reid requires exactly one of initial_checkpoint, resume_checkpoint, "
        "imagenet_checkpoint, or random_model_initialization=true"
    )
    if override_error != expected_override_error:
        raise AssertionError(
            f"Unexpected stage override validation: {override_error!r}"
        )

    acceleration_cases = [
        ("prefetch_factor", 0, "training.reid.prefetch_factor must be positive"),
        ("checkpoint_every", 0, "training.reid.checkpoint_every must be positive"),
        ("amp", "true", "training.reid.amp must be boolean"),
    ]
    with tempfile.TemporaryDirectory(prefix="sbea-reid-acceleration-") as temporary:
        temporary_root = Path(temporary)
        for index, (key, value, expected) in enumerate(acceleration_cases):
            invalid = yaml.safe_load(args.config.read_text(encoding="utf-8"))
            invalid["training"]["enabled"] = True
            invalid["training"]["reid"][key] = value
            path = temporary_root / f"invalid_reid_acceleration_{index}.yaml"
            path.write_text(yaml.safe_dump(invalid, sort_keys=False), encoding="utf-8")
            try:
                load_config(
                    path,
                    check_inputs=False,
                    configured_stages_override=["reid_train"],
                )
            except ConfigurationError as error:
                message = str(error)
            else:
                raise AssertionError(f"Invalid ReID acceleration config accepted: {key}")
            if expected not in message:
                raise AssertionError(
                    f"ReID acceleration {key}: {message!r} does not contain {expected!r}"
                )

    # ReID裁剪必须按完整会话显式划分。配置层先拒绝缺失身份、相机映射错误、
    # 同一路径复用和生产者顺序颠倒，再允许统一stage启动读取大视频。
    valid_reid_dataset = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    valid_reid_dataset["training"]["enabled"] = True
    with tempfile.TemporaryDirectory(prefix="sbea-reid-dataset-config-") as temporary:
        valid_path = Path(temporary) / "valid_reid_dataset.yaml"
        valid_path.write_text(
            yaml.safe_dump(valid_reid_dataset, sort_keys=False), encoding="utf-8"
        )
        load_config(
            valid_path,
            check_inputs=False,
            configured_stages_override=["reid_dataset", "reid_manifest"],
        )

        session_cases = []
        missing_identity = yaml.safe_load(
            yaml.safe_dump(valid_reid_dataset, sort_keys=False)
        )
        missing_identity["training"]["reid"]["sessions"] = [
            session
            for session in missing_identity["training"]["reid"]["sessions"]
            if session["name"] != "mouse02_day02_val"
        ]
        session_cases.append(
            (
                missing_identity,
                ["reid_dataset"],
                "training.reid.sessions missing val animals: ['mouse_02']",
            )
        )

        missing_camera = yaml.safe_load(
            yaml.safe_dump(valid_reid_dataset, sort_keys=False)
        )
        missing_camera["training"]["reid"]["sessions"][0]["cameras"].pop("right")
        session_cases.append(
            (
                missing_camera,
                ["reid_dataset"],
                "cameras must exactly match configured cameras",
            )
        )

        reused_path = yaml.safe_load(yaml.safe_dump(valid_reid_dataset, sort_keys=False))
        sessions = reused_path["training"]["reid"]["sessions"]
        sessions[2]["cameras"]["top"]["video"] = sessions[0]["cameras"]["top"]["video"]
        session_cases.append(
            (reused_path, ["reid_dataset"], "ReID input path is reused by")
        )
        session_cases.append(
            (
                valid_reid_dataset,
                ["reid_manifest", "reid_dataset"],
                "reid_dataset must precede reid_manifest in pipeline.stages",
            )
        )

        for index, (invalid, stages, expected_fragment) in enumerate(session_cases):
            invalid_path = Path(temporary) / f"invalid_reid_session_{index}.yaml"
            invalid_path.write_text(
                yaml.safe_dump(invalid, sort_keys=False), encoding="utf-8"
            )
            try:
                load_config(
                    invalid_path,
                    check_inputs=False,
                    configured_stages_override=stages,
                )
            except ConfigurationError as error:
                session_error = str(error)
            else:
                raise AssertionError(f"Invalid ReID session case {index} was accepted")
            if expected_fragment not in session_error:
                raise AssertionError(
                    f"ReID session case {index}: {session_error!r} does not contain "
                    f"{expected_fragment!r}"
                )
    bypass = subprocess.run(
        [
            sys.executable, str(ROOT / "scripts" / "run_pipeline.py"),
            "--config", str(args.config), "--skip-input-existence-check",
        ],
        cwd=ROOT, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
    )
    bypass_message = "--skip-input-existence-check is only allowed with --validate-only"
    if bypass.returncode != 2 or bypass_message not in bypass.stdout:
        raise AssertionError(f"Unsafe input-check bypass was not rejected:\n{bypass.stdout}")
    stage_cli_cases = [
        ("", "--stages must contain at least one stage"),
        ("preflight,preflight", "--stages contains duplicate stage names"),
        ("preflight,unsupported", "Unsupported pipeline stages"),
    ]
    for stages, expected_error in stage_cli_cases:
        completed = subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts" / "run_pipeline.py"),
                "--config",
                str(args.config),
                "--stages",
                stages,
                "--validate-only",
                "--skip-input-existence-check",
            ],
            cwd=ROOT,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        if completed.returncode != 2 or expected_error not in completed.stdout:
            raise AssertionError(
                f"Invalid --stages case was not rejected: {stages!r}\n{completed.stdout}"
            )
    training_cli_payload = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    training_cli_payload["training"]["enabled"] = True
    with tempfile.TemporaryDirectory(prefix="sbea-training-cli-") as temporary:
        training_cli_config = Path(temporary) / "training.yaml"
        training_cli_config.write_text(
            yaml.safe_dump(training_cli_payload, sort_keys=False), encoding="utf-8"
        )
        valid_reid_cli = subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts" / "train.py"),
                "--config",
                str(training_cli_config),
                "--stages",
                "reid_dataset,reid_manifest",
                "--validate-only",
                "--skip-input-existence-check",
            ],
            cwd=ROOT,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        if valid_reid_cli.returncode != 0:
            raise AssertionError(
                f"Valid ReID dataset CLI was rejected:\n{valid_reid_cli.stdout}"
            )
        valid_coca_cli = subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts" / "train.py"),
                "--config",
                str(training_cli_config),
                "--stages",
                "coca_dataset",
                "--validate-only",
                "--skip-input-existence-check",
            ],
            cwd=ROOT,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        if valid_coca_cli.returncode != 0:
            raise AssertionError(
                f"Valid COCA manifest CLI was rejected:\n{valid_coca_cli.stdout}"
            )
    print(json.dumps({
        "success": True,
        "valid_config_accepted": True,
        "unknown_identity_key_rejected": True,
        "visualization_contract_cases_rejected": len(visualization_cases),
        "training_hyperparameter_cases_rejected": len(training_cases),
        "coca_session_manifest_cases_rejected": len(coca_cases),
        "coca_dataset_cli_registered": True,
        "stage_override_training_contract_enforced": True,
        "reid_acceleration_cases_rejected": len(acceleration_cases),
        "reid_dataset_session_cases_rejected": len(session_cases),
        "reid_dataset_cli_registered": True,
        "invalid_stage_cli_cases_rejected": len(stage_cli_cases),
        "unsafe_input_check_bypass_rejected": True,
        "message": message,
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
