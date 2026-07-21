#!/usr/bin/env python3
"""配置驱动、可断点续跑的 Linux/Python SBeA 统一编排入口。"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from sbea_linux.config import ConfigurationError, load_config
from sbea_linux.pipeline.stages.behavior import (
    run_behavior_l1,
    run_behavior_l2_aca,
    run_behavior_l2_init,
    run_behavior_consensus,
    run_behavior_map,
    run_social_features,
)
from sbea_linux.pipeline.stages.inference import (
    run_identity,
    run_pose2d,
    run_preflight,
    run_quality_report,
    run_reconstruction,
    run_segmentation,
    run_sync_check,
)
from sbea_linux.pipeline.stages.training import (
    run_coca_dataset,
    run_dlc_dataset,
    run_dlc_train,
    run_reid_dataset,
    run_reid_manifest,
    run_reid_train,
    run_vistr_train,
    run_yolact_dataset,
    run_yolact_pseudo,
    run_yolact_train,
)
from sbea_linux.pipeline.runtime import atomic_json, validate_project_root
from sbea_linux.provenance import (
    configuration_fingerprint,
    external_input_fingerprints,
    external_input_fingerprint_sha256,
)
from sbea_linux.visualization import generate_stage_visualizations


IMPLEMENTED_STAGES = {
    "yolact_pseudo", "yolact_dataset", "yolact_train", "coca_dataset",
    "vistr_train", "reid_dataset", "reid_manifest", "reid_train",
    "dlc_dataset", "dlc_train",
    "preflight", "sync_check", "segmentation", "pose2d", "reconstruction",
    "identity", "quality_report", "social_features", "behavior_l1",
    "behavior_l2_init", "behavior_l2_aca", "behavior_map", "behavior_consensus",
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """解析统一流水线参数；显式 ``argv`` 便于测试和二次开发调用。"""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--device", default=None, help="Override inference.device, e.g. cuda:0")
    parser.add_argument(
        "--stages", help=(
            "Comma-separated stages; implemented: "
            "yolact_pseudo,yolact_dataset,yolact_train,coca_dataset,vistr_train,"
            "reid_dataset,reid_manifest,reid_train,"
            "dlc_dataset,dlc_train,"
            "preflight,sync_check,segmentation,pose2d,reconstruction,identity,quality_report,"
            "social_features,"
            "behavior_l1,behavior_l2_init,behavior_l2_aca,behavior_map,behavior_consensus"
        )
    )
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument(
        "--skip-input-existence-check",
        action="store_true",
        help=(
            "仅与 --validate-only 联用，在没有服务器数据的机器上做 YAML 结构检查；"
            "正式运行禁止使用"
        ),
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """验证配置/输入指纹后，按 YAML 顺序运行阶段及其可视化门禁。"""
    args = parse_args(argv)
    try:
        if args.skip_input_existence_check and not args.validate_only:
            raise ConfigurationError(
                "--skip-input-existence-check is only allowed with --validate-only"
            )
        requested_stages = None
        if args.stages is not None:
            requested_stages = [
                value.strip() for value in args.stages.split(",") if value.strip()
            ]
            if not requested_stages:
                raise ConfigurationError("--stages must contain at least one stage")
            if len(set(requested_stages)) != len(requested_stages):
                raise ConfigurationError("--stages contains duplicate stage names")
            unknown_override = set(requested_stages) - IMPLEMENTED_STAGES
            if unknown_override:
                raise ConfigurationError(
                    f"Stages not migrated in unified runner yet: {sorted(unknown_override)}"
                )
        config = load_config(
            args.config,
            check_inputs=not args.skip_input_existence_check,
            configured_stages_override=requested_stages,
        )
        device = args.device or config.raw.get("inference", {}).get("device", "cuda:0")
        if not (device == "cpu" or device.startswith("cuda:")):
            raise ConfigurationError(f"Unsupported device: {device}")
        stages = (
            requested_stages
            if requested_stages is not None
            else [
                str(value)
                for value in config.raw.get("pipeline", {}).get(
                    "stages", ["segmentation", "pose2d"]
                )
            ]
        )
        unknown = set(stages) - IMPLEMENTED_STAGES
        if unknown:
            raise ConfigurationError(
                f"Stages not migrated in unified runner yet: {sorted(unknown)}"
            )
        config_fingerprint = configuration_fingerprint(config, device)
        input_fingerprints = (
            {}
            if args.skip_input_existence_check
            else external_input_fingerprints(config, stages)
        )
        input_fingerprint = external_input_fingerprint_sha256(input_fingerprints)
        manifest = {
            "schema_version": 3,
            "config": str(config.path),
            "config_fingerprint_sha256": config_fingerprint,
            "external_input_fingerprint_sha256": input_fingerprint,
            "external_input_fingerprints": input_fingerprints,
            "project": config.raw["project"]["name"],
            "device": device,
            "camera_count": len(config.cameras),
            "animal_count": config.raw["dataset"]["animal_count"],
            "keypoint_count": len(config.keypoints),
            "fps": config.raw["dataset"]["fps"],
            "validated_at": time.time(),
            "entry_input_existence_check_skipped": bool(args.skip_input_existence_check),
            "requested_stages": stages,
        }
        if not args.validate_only:
            config.output_dir.mkdir(parents=True, exist_ok=True)
            manifest_path = config.output_dir / "manifest.json"
            resume = bool(config.raw["project"].get("resume", True))
            if resume and manifest_path.is_file():
                previous = json.loads(manifest_path.read_text(encoding="utf-8"))
                if previous.get("config_fingerprint_sha256") != config_fingerprint:
                    raise ConfigurationError(
                        "Refusing to resume outputs produced by a different or legacy config; "
                        "use a new project.output_dir"
                    )
                if input_fingerprints:
                    if (
                        previous.get("schema_version", 0) < 3
                        or "external_input_fingerprint_sha256" not in previous
                    ):
                        raise ConfigurationError(
                            "Refusing to resume external inputs with a legacy manifest; "
                            "independently verify the outputs, then migrate the manifest"
                        )
                    if previous.get(
                        "external_input_fingerprint_sha256"
                    ) != input_fingerprint:
                        raise ConfigurationError(
                            "Refusing to resume because external input content changed at "
                            "the configured path; use a new project.output_dir"
                        )
            atomic_json(manifest_path, manifest)
        print(json.dumps(manifest, ensure_ascii=False))
        if args.validate_only:
            return 0
        # 真正执行阶段前再检查源码根目录；纯 YAML 校验不需要加载官方模型代码。
        validate_project_root()
        resume = bool(config.raw["project"].get("resume", True))

        # 注册表保留 YAML 中的阶段顺序，也让新增阶段无需继续扩展一长串 if。
        # lambda 只负责统一不同函数签名，实际阶段实现仍可被调试器单独进入。
        runners = {
            "preflight": lambda: run_preflight(config, resume),
            "sync_check": lambda: run_sync_check(config, resume),
            "yolact_pseudo": lambda: run_yolact_pseudo(config, device, resume),
            "yolact_dataset": lambda: run_yolact_dataset(config, resume),
            "yolact_train": lambda: run_yolact_train(config, device, resume),
            "coca_dataset": lambda: run_coca_dataset(config, resume),
            "vistr_train": lambda: run_vistr_train(config, device, resume),
            "reid_dataset": lambda: run_reid_dataset(config, resume),
            "reid_manifest": lambda: run_reid_manifest(config, resume),
            "reid_train": lambda: run_reid_train(config, device, resume),
            "dlc_dataset": lambda: run_dlc_dataset(config, resume),
            "dlc_train": lambda: run_dlc_train(config, device, resume),
            "segmentation": lambda: run_segmentation(config, device, resume),
            "pose2d": lambda: run_pose2d(config, device, resume),
            "reconstruction": lambda: run_reconstruction(config, resume),
            "identity": lambda: run_identity(config, device, resume),
            "quality_report": lambda: run_quality_report(config, resume),
            "social_features": lambda: run_social_features(config, resume),
            "behavior_l1": lambda: run_behavior_l1(config, resume),
            "behavior_l2_init": lambda: run_behavior_l2_init(config, resume),
            "behavior_l2_aca": lambda: run_behavior_l2_aca(config, device, resume),
            "behavior_map": lambda: run_behavior_map(config, resume),
            "behavior_consensus": lambda: run_behavior_consensus(config, resume),
        }
        for stage in stages:
            runners[stage]()
            # 每个数据阶段完成后立即生成可视化。required=true 时，空图、空视频或
            # 解码失败都会使流水线非零退出，不能只靠数值文件宣称阶段完成。
            generate_stage_visualizations(config, stage)
        return 0
    except (ConfigurationError, RuntimeError, subprocess.CalledProcessError) as error:
        print(f"pipeline failed: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
