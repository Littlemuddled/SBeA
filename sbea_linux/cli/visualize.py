"""为已有 SBeA 阶段结果补生成并严格校验 PNG/MP4。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from sbea_linux.config import ConfigurationError, load_config
from sbea_linux.visualization import generate_stage_visualizations


ALL_INFERENCE_STAGES = [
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


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """解析补可视化命令；显式 ``argv`` 便于单元测试。"""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--stages",
        help="逗号分隔；默认使用 YAML pipeline.stages，all 表示全部推理/行为阶段",
    )
    parser.add_argument("--force", action="store_true", help="覆盖已有可视化")
    parser.add_argument(
        "--skip-input-existence-check",
        action="store_true",
        help="仅用于流水线中间阶段；仍会严格检查当前阶段的可视化输入",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """按阶段生成可视化，并用非零退出码暴露任何空文件或解码错误。"""

    args = parse_args(argv)
    try:
        config = load_config(
            args.config, check_inputs=not args.skip_input_existence_check
        )
        if args.stages == "all":
            stages = ALL_INFERENCE_STAGES
        elif args.stages:
            stages = [value.strip() for value in args.stages.split(",") if value.strip()]
        else:
            stages = list(config.raw.get("pipeline", {}).get("stages", []))
        if not stages:
            raise ConfigurationError("没有需要可视化的阶段")

        manifests = []
        for stage in stages:
            manifest = generate_stage_visualizations(config, stage, force=args.force)
            manifests.append(manifest)
            print(json.dumps(manifest, ensure_ascii=False), flush=True)
        print(
            json.dumps(
                {
                    "success": True,
                    "stage_count": len(manifests),
                    "visual_file_count": sum(
                        len(item["output_files"]) for item in manifests
                    ),
                },
                ensure_ascii=False,
            )
        )
        return 0
    except (ConfigurationError, RuntimeError, ValueError, KeyError, OSError) as error:
        print(f"visualization failed: {error}", file=sys.stderr)
        return 2
