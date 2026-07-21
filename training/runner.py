#!/usr/bin/env python3
"""配置驱动的独立模型训练入口。"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from sbea.config import ConfigurationError, load_config
from sbea.pipeline.runtime import atomic_json, validate_project_root
from sbea.provenance import (
    configuration_fingerprint,
    external_input_fingerprint_sha256,
    external_input_fingerprints,
)
from sbea.visualization import generate_stage_visualizations
from training.pipeline import (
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


TRAINING_STAGES = {
    "yolact_pseudo",
    "yolact_dataset",
    "yolact_train",
    "coca_dataset",
    "vistr_train",
    "reid_dataset",
    "reid_manifest",
    "reid_train",
    "dlc_dataset",
    "dlc_train",
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--device", default=None, help="训练设备，例如 cuda:0")
    parser.add_argument(
        "--stages",
        help="逗号分隔的训练阶段；省略时从配置文件的 pipeline.stages 中筛选",
    )
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument(
        "--skip-input-existence-check",
        action="store_true",
        help="仅用于无数据机器上的配置结构检查",
    )
    return parser.parse_args(argv)


def _selected_stages(args: argparse.Namespace, configured: list[str]) -> list[str]:
    if args.stages:
        stages = [value.strip() for value in args.stages.split(",") if value.strip()]
    else:
        stages = [stage for stage in configured if stage in TRAINING_STAGES]
    if not stages:
        raise ConfigurationError("未选择任何训练阶段")
    if len(stages) != len(set(stages)):
        raise ConfigurationError("训练阶段不能重复")
    unknown = set(stages) - TRAINING_STAGES
    if unknown:
        raise ConfigurationError(f"未知训练阶段: {sorted(unknown)}")
    return stages


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        if args.skip_input_existence_check and not args.validate_only:
            raise ConfigurationError(
                "--skip-input-existence-check 只能与 --validate-only 联用"
            )
        preliminary = load_config(args.config, check_inputs=False)
        if not bool(preliminary.raw.get("training", {}).get("enabled", False)):
            raise ConfigurationError(
                "training.enabled must be true when using the training entrypoint"
            )
        configured = [
            str(value)
            for value in preliminary.raw.get("pipeline", {}).get("stages", [])
        ]
        stages = _selected_stages(args, configured)
        config = load_config(
            args.config,
            check_inputs=not args.skip_input_existence_check,
            configured_stages_override=stages,
        )
        device = args.device or config.raw.get("inference", {}).get("device", "cuda:0")
        if not (device == "cpu" or device.startswith("cuda:")):
            raise ConfigurationError(f"不支持的训练设备: {device}")

        config_fingerprint = configuration_fingerprint(config, device)
        inputs = (
            {}
            if args.skip_input_existence_check
            else external_input_fingerprints(config, stages)
        )
        manifest = {
            "schema_version": 1,
            "config": str(config.path),
            "config_fingerprint_sha256": config_fingerprint,
            "external_input_fingerprint_sha256": external_input_fingerprint_sha256(inputs),
            "external_input_fingerprints": inputs,
            "device": device,
            "stages": stages,
            "validated_at": time.time(),
        }
        print(json.dumps(manifest, ensure_ascii=False))
        if args.validate_only:
            return 0

        validate_project_root()
        training_root = config.output_dir / "training"
        training_root.mkdir(parents=True, exist_ok=True)
        atomic_json(training_root / "training_manifest.json", manifest)
        resume = bool(config.raw["project"].get("resume", True))
        runners = {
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
        }
        for stage in stages:
            runners[stage]()
            generate_stage_visualizations(config, stage)
        return 0
    except (ConfigurationError, RuntimeError, subprocess.CalledProcessError) as error:
        print(f"training failed: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
