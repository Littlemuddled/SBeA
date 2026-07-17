#!/usr/bin/env python3
"""为已有 SBeA 阶段结果补生成并严格校验 PNG/MP4。

这个文件只保留命令行适配；所有实际实现位于
``sbea_linux.visualization``，便于单元测试和调试器逐函数进入。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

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
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--stages",
        help="逗号分隔；默认使用 YAML pipeline.stages，all 表示全部推理/行为阶段",
    )
    parser.add_argument("--force", action="store_true", help="覆盖已有可视化")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        config = load_config(args.config)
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


if __name__ == "__main__":
    raise SystemExit(main())
