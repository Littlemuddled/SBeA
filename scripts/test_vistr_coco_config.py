#!/usr/bin/env python3
"""验证VisTR COCO初始化配置的正例和互斥负例。"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import yaml

from sbea_linux.config import ConfigurationError, load_config


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-config", type=Path, required=True)
    parser.add_argument("--coco-checkpoint", type=Path, required=True)
    args = parser.parse_args()
    payload = yaml.safe_load(args.base_config.read_text(encoding="utf-8"))
    vistr = payload["training"]["vistr"]
    vistr["initial_checkpoint"] = None
    vistr["resume_checkpoint"] = None
    vistr["random_model_initialization"] = False
    vistr["coco_pretrained_checkpoint"] = str(args.coco_checkpoint.resolve())
    with tempfile.TemporaryDirectory(prefix="sbea-vistr-coco-config-") as temporary:
        root = Path(temporary)
        positive = root / "positive.yaml"
        positive.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
        load_config(positive, check_inputs=True)

        duplicate = yaml.safe_load(yaml.safe_dump(payload))
        duplicate["training"]["vistr"]["random_model_initialization"] = True
        duplicate_path = root / "duplicate.yaml"
        duplicate_path.write_text(yaml.safe_dump(duplicate, sort_keys=False), encoding="utf-8")
        try:
            load_config(duplicate_path, check_inputs=True)
        except ConfigurationError as error:
            assert "exactly one" in str(error)
        else:
            raise AssertionError("COCO and random VisTR initialization were both accepted")

        no_architecture = yaml.safe_load(yaml.safe_dump(payload))
        no_architecture["training"]["vistr"]["architecture_checkpoint"] = None
        no_architecture_path = root / "no_architecture.yaml"
        no_architecture_path.write_text(
            yaml.safe_dump(no_architecture, sort_keys=False), encoding="utf-8"
        )
        try:
            load_config(no_architecture_path, check_inputs=True)
        except ConfigurationError as error:
            assert "requires architecture_checkpoint" in str(error)
        else:
            raise AssertionError("COCO VisTR initialization without architecture was accepted")
    print("vistr_coco_config_test=passed positive=1 rejected=2")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

