"""行为模块聚类CSV的严格读取和逐帧展开。"""

from __future__ import annotations

import csv
import hashlib
from pathlib import Path
from typing import Any

import numpy as np


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(4 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def read_cluster_timeline(path: Path) -> dict[str, Any]:
    """读取``behavior_map/clusters.csv``并展开为逐帧标签。"""

    path = path.expanduser().resolve()
    if not path.is_file() or path.stat().st_size == 0:
        raise RuntimeError(f"行为聚类CSV缺失或为空: {path}")
    with path.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    required = {"module", "start_frame", "end_frame", "cluster"}
    if not rows or not required <= set(rows[0]):
        raise RuntimeError(f"行为聚类CSV字段不完整: {path}")
    starts = np.asarray([int(row["start_frame"]) for row in rows], dtype=np.int64)
    ends = np.asarray([int(row["end_frame"]) for row in rows], dtype=np.int64)
    labels = np.asarray([int(row["cluster"]) for row in rows], dtype=np.int64)
    modules = np.asarray([int(row["module"]) for row in rows], dtype=np.int64)
    if (
        starts[0] != 0
        or np.any(ends <= starts)
        or not np.array_equal(ends[:-1], starts[1:])
        or not np.array_equal(modules, np.arange(len(rows)))
    ):
        raise RuntimeError(f"行为模块必须从0开始、连续、正长度且编号有序: {path}")
    frame_labels = np.empty(int(ends[-1]), dtype=np.int64)
    for start, end, label in zip(starts, ends, labels):
        frame_labels[start:end] = label
    module_boundaries = starts[1:]
    transition_boundaries = starts[1:][labels[1:] != labels[:-1]]
    return {
        "path": path,
        "sha256": _sha256(path),
        "size_bytes": path.stat().st_size,
        "starts": starts,
        "ends": ends,
        "module_labels": labels,
        "frame_labels": frame_labels,
        "module_boundaries": module_boundaries,
        "transition_boundaries": transition_boundaries,
    }
