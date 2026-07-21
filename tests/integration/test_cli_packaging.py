#!/usr/bin/env python3
"""不启动模型的 CLI/包结构冒烟测试。

测试故意只解析参数和检查入口，适合在安装完成后立即运行；真实 GPU 和完整公开
数据回归仍由服务器上的流水线验收负责。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

# 允许在尚未执行 editable install 时先从源码检出做同一组结构测试。
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import sbea
from sbea.cli.batch import parse_args as parse_batch_args
from sbea.cli.validate_visuals import parse_args as parse_validation_args
from sbea.cli.visualize import parse_args as parse_visualization_args
from sbea.behavior.consensus_cli import parse_args as parse_consensus_args
from sbea.evaluation.behavior_stability_cli import parse_args as parse_stability_args
from sbea.pipeline.runner import parse_args as parse_pipeline_args
from sbea.pipeline.runtime import validate_project_root
from training.runner import parse_args as parse_training_args
from training.evaluation.runner import build_parser as build_evaluation_parser


def main() -> int:
    root = validate_project_root()
    fixture = Path("/tmp/sbea-config.yaml")
    output = Path("/tmp/sbea-output")

    pipeline = parse_pipeline_args(["--config", str(fixture), "--validate-only"])
    visualization = parse_visualization_args(["--config", str(fixture)])
    validation = parse_validation_args(["--output-dir", str(output)])
    batch = parse_batch_args(
        [
            "--config",
            str(fixture),
            "--output-summary",
            "/tmp/sbea-batch.json",
        ]
    )
    consensus = parse_consensus_args(
        ["--map-root", "/tmp/map-a", "--output-dir", "/tmp/consensus"]
    )
    stability = parse_stability_args(
        [
            "--left-clusters", "/tmp/left.csv",
            "--right-clusters", "/tmp/right.csv",
            "--output-dir", "/tmp/stability",
        ]
    )
    training = parse_training_args(
        ["--config", str(fixture), "--stages", "vistr_train", "--validate-only"]
    )
    evaluation = build_evaluation_parser().parse_args(
        [
            "reid",
            "--checkpoint", "/tmp/reid.pt",
            "--manifest", "/tmp/reid.csv",
            "--output-root", "/tmp/reid-evaluation",
        ]
    )
    assert pipeline.validate_only is True
    assert visualization.config == fixture
    assert validation.output_dir == output
    assert batch.device == "cuda:0"
    assert consensus.map_root == [Path("/tmp/map-a")]
    assert stability.minimum_adjusted_rand_index == 0.8
    assert training.stages == "vistr_train"
    assert evaluation.model == "reid"

    print(
        json.dumps(
            {
                "success": True,
                "version": sbea.__version__,
                "project_root": str(root),
                "entrypoints": [
                    "sbea",
                    "sbea-batch",
                    "sbea-visualize",
                    "sbea-validate-visuals",
                    "sbea-behavior-stability",
                    "sbea-behavior-consensus",
                    "scripts/train.py",
                    "scripts/evaluate.py",
                ],
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
