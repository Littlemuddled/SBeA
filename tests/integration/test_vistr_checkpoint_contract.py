#!/usr/bin/env python3
"""VisTR 断点历史、命名和不完整断点拒绝规则的纯 Python 回归。"""

from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from sbea.models.vistr.checkpoints import (
    REQUIRED_RESUME_KEYS,
    append_vistr_history,
    validate_vistr_resume_metadata,
    vistr_epoch_checkpoint_name,
)


def main() -> int:
    history = append_vistr_history([], epoch=0, stats={"loss": 3.5, "lr": 1e-4})
    history = append_vistr_history(history, epoch=1, stats={"loss": 2.2, "lr": 1e-4})
    checkpoint = {
        "epoch": 1,
        "training_history": history,
        "training_elapsed_seconds": 123.0,
        "training_provenance": {"root_initialization_mode": "from_scratch"},
        **{key: object() for key in REQUIRED_RESUME_KEYS if key not in {
            "training_history", "training_elapsed_seconds", "training_provenance"
        }},
    }
    assert validate_vistr_resume_metadata(checkpoint) == history
    assert vistr_epoch_checkpoint_name(0) == "checkpoint_epoch_0001.pth"
    assert vistr_epoch_checkpoint_name(13) == "checkpoint_epoch_0014.pth"

    try:
        append_vistr_history(history, epoch=3, stats={"loss": 1.0})
    except ValueError:
        pass
    else:
        raise AssertionError("历史跳号不应通过")
    try:
        validate_vistr_resume_metadata({"epoch": 1, "training_history": history})
    except ValueError as error:
        assert "exact-resume metadata" in str(error)
    else:
        raise AssertionError("缺 RNG/采样器状态的不完整断点不应恢复")
    print("VISTR_CHECKPOINT_CONTRACT_TEST_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
