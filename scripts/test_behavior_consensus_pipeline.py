#!/usr/bin/env python3
"""统一流水线行为共识配置契约回归。"""

from __future__ import annotations

import copy
import sys
import tempfile
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sbea_linux.config import ConfigurationError, load_config  # noqa: E402
from sbea_linux.pipeline.runner import parse_args  # noqa: E402


def _write(root: Path, payload: dict, name: str) -> Path:
    path = root / f"{name}.yaml"
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return path


def _reject(root: Path, payload: dict, name: str) -> None:
    try:
        load_config(_write(root, payload, name), check_inputs=False)
    except ConfigurationError:
        return
    raise AssertionError(f"非法行为共识配置没有被拒绝: {name}")


def main() -> int:
    template = yaml.safe_load(
        (ROOT / "configs" / "custom_dataset.example.yaml").read_text(encoding="utf-8")
    )
    with tempfile.TemporaryDirectory(prefix="sbea-consensus-config-") as directory:
        root = Path(directory)
        valid = _write(root, template, "valid")
        loaded = load_config(valid, check_inputs=False)
        assert loaded.raw["pipeline"]["stages"][-1] == "behavior_consensus"
        assert parse_args(["--config", str(valid), "--stages", "behavior_consensus"]).stages

        even = copy.deepcopy(template)
        even["behavior"]["consensus"]["seeds"] = [42, 43, 44, 45]
        _reject(root, even, "even-seeds")

        duplicate = copy.deepcopy(template)
        duplicate["behavior"]["consensus"]["seeds"] = [42, 43, 43]
        _reject(root, duplicate, "duplicate-seeds")

        missing_base = copy.deepcopy(template)
        missing_base["behavior"]["consensus"]["seeds"] = [43, 44, 45]
        _reject(root, missing_base, "missing-base-seed")

        wrong_order = copy.deepcopy(template)
        stages = wrong_order["pipeline"]["stages"]
        stages.remove("behavior_consensus")
        stages.insert(stages.index("behavior_map"), "behavior_consensus")
        _reject(root, wrong_order, "wrong-stage-order")

        invalid_threshold = copy.deepcopy(template)
        invalid_threshold["behavior"]["consensus"]["minimum_leave_one_out_ari"] = 1.01
        _reject(root, invalid_threshold, "threshold-over-one")
    print(
        "behavior consensus pipeline tests passed: "
        "valid=1 even=1 duplicate=1 missing_base=1 order=1 threshold=1"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
