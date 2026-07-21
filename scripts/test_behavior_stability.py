#!/usr/bin/env python3
"""行为稳定性评价器的标签置换、失败门禁和坏区间回归。"""

from __future__ import annotations

import csv
import sys
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sbea_linux.evaluation.behavior_stability import compare_behavior_clusterings  # noqa: E402


def write_clusters(path: Path, rows: list[tuple[int, int, int]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["module", "start_frame", "end_frame", "embedding_x", "embedding_y", "cluster"])
        for module, (start, end, label) in enumerate(rows):
            writer.writerow([module, start, end, float(module), 0.0, label])
    return path


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="sbea-behavior-stability-") as directory:
        root = Path(directory)
        left = write_clusters(
            root / "left.csv", [(0, 10, 1), (10, 20, 1), (20, 35, 2), (35, 50, 3)]
        )
        # 标签整体置换但逐帧划分一致；ARI/NMI和两种边界都必须为1。
        permuted = write_clusters(
            root / "permuted.csv", [(0, 10, 7), (10, 20, 7), (20, 35, 9), (35, 50, 4)]
        )
        passed = compare_behavior_clusterings(
            left_clusters=left,
            right_clusters=permuted,
            output_dir=root / "passed",
            boundary_tolerance_frames=0,
        )
        assert passed["quality_passed"] is True
        assert passed["adjusted_rand_index"] == 1.0
        assert passed["module_boundary_metrics"]["f1"] == 1.0
        assert passed["behavior_transition_boundary_metrics"]["f1"] == 1.0

        unstable = write_clusters(
            root / "unstable.csv", [(0, 7, 1), (7, 15, 2), (15, 25, 1), (25, 50, 2)]
        )
        failed = compare_behavior_clusterings(
            left_clusters=left,
            right_clusters=unstable,
            output_dir=root / "failed",
            boundary_tolerance_frames=0,
            minimum_adjusted_rand_index=0.95,
            minimum_module_boundary_f1=0.95,
            minimum_transition_boundary_f1=0.95,
        )
        assert failed["quality_passed"] is False

        malformed = write_clusters(root / "malformed.csv", [(0, 10, 1), (11, 20, 2)])
        try:
            compare_behavior_clusterings(
                left_clusters=left,
                right_clusters=malformed,
                output_dir=root / "malformed-output",
            )
        except RuntimeError:
            pass
        else:
            raise AssertionError("不连续行为区间没有被拒绝")
    print("behavior stability tests passed: permutation=1 quality_failure=1 malformed=1")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
