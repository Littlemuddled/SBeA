#!/usr/bin/env python3
"""验证DLC 2.2恢复训练的绝对/相对学习率步数转换。"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sbea_linux.training.dlc_schedule import (
    resume_relative_multi_step,
    snapshot_iteration,
)


def main() -> int:
    schedule = [[0.005, 10_000], [0.02, 430_000], [0.002, 730_000], [0.001, 1_030_000]]
    relative, provenance = resume_relative_multi_step(
        schedule, resume_iteration=600_000, requested_max_iteration=1_030_000
    )
    assert relative == [[0.002, 130_000], [0.001, 430_000]]
    assert provenance["effective_absolute_multi_step"] == [
        [0.002, 730_000],
        [0.001, 1_030_000],
    ]
    assert provenance["effective_final_iteration"] == 1_030_000

    after_decay, _ = resume_relative_multi_step(
        schedule, resume_iteration=750_000, requested_max_iteration=1_030_000
    )
    assert after_decay == [[0.001, 280_000]]
    clipped, _ = resume_relative_multi_step(
        schedule, resume_iteration=600_000, requested_max_iteration=800_000
    )
    assert clipped == [[0.002, 130_000], [0.001, 200_000]]
    assert snapshot_iteration(Path("/tmp/snapshot-600000")) == 600_000

    rejected = 0
    for invalid in (
        lambda: resume_relative_multi_step(
            schedule, resume_iteration=1_030_000, requested_max_iteration=1_030_000
        ),
        lambda: resume_relative_multi_step(
            [[0.01, 100], [0.001, 90]],
            resume_iteration=50,
            requested_max_iteration=100,
        ),
        lambda: snapshot_iteration(Path("/tmp/not-a-snapshot")),
    ):
        try:
            invalid()
        except ValueError:
            rejected += 1
        else:
            raise AssertionError("错误的DLC恢复计划未被拒绝")
    assert rejected == 3
    print("DLC_RESUME_SCHEDULE_OK corrected=3 rejected=3")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
