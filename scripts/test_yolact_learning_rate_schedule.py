#!/usr/bin/env python3
"""YOLACT官方warmup、阶梯衰减和断点全局iteration的最小回归。"""

from __future__ import annotations

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sbea_linux.training.yolact_schedule import scheduled_learning_rate


def _lr(iteration: int) -> float:
    return scheduled_learning_rate(
        iteration=iteration,
        base_learning_rate=1e-3,
        warmup_initial_learning_rate=1e-4,
        warmup_until=500,
        learning_rate_steps=(1_000, 2_000),
        gamma=0.1,
    )


def main() -> int:
    expected = {
        0: 1e-4,
        250: 5.5e-4,
        500: 1e-3,
        501: 1e-3,
        999: 1e-3,
        1_000: 1e-4,
        1_999: 1e-4,
        2_000: 1e-5,
    }
    for iteration, value in expected.items():
        assert math.isclose(_lr(iteration), value, rel_tol=0, abs_tol=1e-12), (
            iteration,
            _lr(iteration),
            value,
        )
    # 恢复训练直接传保存的全局iteration；不能从warmup起点重新开始。
    assert _lr(1_234) == 1e-4
    failed = False
    try:
        scheduled_learning_rate(
            iteration=0,
            base_learning_rate=1e-3,
            warmup_initial_learning_rate=1e-4,
            warmup_until=500,
            learning_rate_steps=(20, 10),
            gamma=0.1,
        )
    except ValueError:
        failed = True
    assert failed, "乱序step必须明确失败"
    print("YOLACT_LEARNING_RATE_SCHEDULE_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
