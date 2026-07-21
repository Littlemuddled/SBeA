#!/usr/bin/env python3
"""共识行为图谱的置换不变、确定性和输入拒绝回归。"""

from __future__ import annotations

import csv
import json
import sys
import tempfile
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sbea_linux.behavior.consensus import build_behavior_consensus  # noqa: E402


def build_map(root: Path, *, seed: int, labels: list[int], starts: list[int] | None = None) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    count = len(labels)
    starts = starts or [index * 10 for index in range(count)]
    ends = [*starts[1:], starts[-1] + 10]
    with (root / "clusters.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["module", "start_frame", "end_frame", "embedding_x", "embedding_y", "cluster"])
        for index, (start, end, label) in enumerate(zip(starts, ends, labels)):
            writer.writerow([index, start, end, float(index), 0.0, label])
    # 测试只验证共识契约；对角为1、有限且对称即可证明DTAK输入检查生效。
    similarity = np.eye(count, dtype=np.float64)
    similarity += (1.0 - np.eye(count)) * 0.2
    np.save(root / "dtak_similarity.npy", similarity)
    summary = {
        "frame_count": ends[-1],
        "module_count": count,
        "cluster_count": len(set(labels)),
        "dtak_shape": [count, count],
        "dtak_diagonal_maximum_error": 0.0,
        "nan_count": 0,
        "parameters": {"random_seed": seed},
    }
    (root / "behavior_summary.json").write_text(json.dumps(summary), encoding="utf-8")
    return root


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="sbea-behavior-consensus-") as directory:
        root = Path(directory)
        maps = [
            build_map(root / "seed1", seed=1, labels=[1, 1, 2, 2, 3, 3]),
            build_map(root / "seed2", seed=2, labels=[7, 7, 4, 4, 9, 9]),
            build_map(root / "seed3", seed=3, labels=[3, 3, 1, 1, 2, 2]),
        ]
        first = build_behavior_consensus(
            map_roots=maps,
            output_dir=root / "consensus_a",
            embedding_neighbors=5,
            minimum_mean_member_ari=0.99,
            minimum_leave_one_out_ari=0.99,
        )
        second = build_behavior_consensus(
            map_roots=reversed(maps),
            output_dir=root / "consensus_b",
            embedding_neighbors=5,
            minimum_mean_member_ari=0.99,
            minimum_leave_one_out_ari=0.99,
        )
        assert first["quality_passed"] is True
        assert first["mean_member_frame_ari"] == 1.0
        assert first["minimum_leave_one_seed_out_consensus_ari"] == 1.0
        with np.load(root / "consensus_a" / "consensus_labels.npz") as left, np.load(
            root / "consensus_b" / "consensus_labels.npz"
        ) as right:
            assert np.array_equal(left["module_labels"], right["module_labels"])

        duplicate = build_map(root / "duplicate", seed=3, labels=[1, 1, 2, 2, 3, 3])
        try:
            build_behavior_consensus(
                map_roots=[maps[0], maps[2], duplicate],
                output_dir=root / "duplicate-output",
                embedding_neighbors=5,
            )
        except RuntimeError:
            pass
        else:
            raise AssertionError("重复random seed没有被共识入口拒绝")

        different = build_map(
            root / "different-boundaries",
            seed=4,
            labels=[1, 1, 2, 2, 3, 3],
            starts=[0, 9, 20, 30, 40, 50],
        )
        try:
            build_behavior_consensus(
                map_roots=[maps[0], maps[1], different],
                output_dir=root / "boundary-output",
                embedding_neighbors=5,
            )
        except RuntimeError:
            pass
        else:
            raise AssertionError("不同L2边界没有被共识入口拒绝")
    print("behavior consensus tests passed: positive=2 duplicate_rejected=1 boundaries_rejected=1")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
