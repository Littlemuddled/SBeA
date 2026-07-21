#!/usr/bin/env python3
"""验证未来模型豁免只能命中精确生产者、顺序和目标路径。"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from sbea.config import ConfigurationError, load_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    return parser.parse_args()


def _expect_missing(payload: dict, temporary: Path, name: str) -> None:
    path = temporary / f"{name}.yaml"
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    try:
        load_config(path, check_inputs=True)
    except ConfigurationError as error:
        if "checkpoint does not exist" not in str(error):
            raise AssertionError(f"Unexpected {name} error: {error}") from error
    else:
        raise AssertionError(f"Unsafe future model case was accepted: {name}")


def main() -> int:
    args = parse_args()
    # 基准配置中的三条未来路径必须在其生产者位于消费者之前时通过。
    load_config(args.config, check_inputs=True)
    base = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory(prefix="sbea-future-model-") as root:
        temporary = Path(root)
        wrong_path = yaml.safe_load(yaml.safe_dump(base))
        wrong_path["models"]["segmentation"]["checkpoint"] = str(
            temporary / "arbitrary-checkpoint.pth"
        )
        _expect_missing(wrong_path, temporary, "wrong_path")

        wrong_order = yaml.safe_load(yaml.safe_dump(base))
        # 基准任务可能已实际训练出旧checkpoint，不能再把“文件不存在”作为隐含前提。
        # 使用临时输出根构造精确的未来模型路径，确保本测试只验证生产者/消费者顺序。
        future_output = temporary / "future-output"
        wrong_order["project"]["output_dir"] = str(future_output)
        wrong_order["models"]["segmentation"]["checkpoint"] = str(
            future_output / "training" / "vistr_model" / "checkpoint.pth"
        )
        stages = wrong_order["pipeline"]["stages"]
        stages.remove("segmentation")
        stages.insert(0, "segmentation")
        _expect_missing(wrong_order, temporary, "wrong_order")
    print("future_model_validation_passed exact=3 rejected=2")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
