#!/usr/bin/env python3
"""Fail-fast integrity checks for unified Python behavior-stage outputs."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


STAGES = ("behavior_l1", "behavior_l2_init", "behavior_l2_aca", "behavior_map")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--expected-frames", type=int, required=True)
    parser.add_argument("--expected-l2-clusters", type=int, required=True)
    return parser.parse_args()


def load_json(path: Path) -> dict:
    if not path.is_file() or path.stat().st_size == 0:
        raise RuntimeError(f"Missing non-empty JSON: {path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise RuntimeError(f"JSON root is not an object: {path}")
    return value


def require_files(root: Path, names: list[str]) -> None:
    for name in names:
        path = root / name
        if not path.is_file() or path.stat().st_size == 0:
            raise RuntimeError(f"Missing non-empty output: {path}")


def main() -> int:
    args = parse_args()
    stages = args.output_dir / "stages"
    for stage in STAGES:
        status = load_json(stages / stage / "status.json")
        if status.get("success") is not True:
            raise RuntimeError(f"Stage is not successful: {stage}")

    social_feature_count = None
    social_stage_validation = "absent"
    social_root = stages / "social_features"
    if (social_root / "status.json").is_file():
        social_status = load_json(social_root / "status.json")
        social = load_json(social_root / "social_features_summary.json")
        if (
            social_status.get("success") is not True
            or social.get("frame_count") != args.expected_frames
            or social.get("nan_count") != 0
            or social.get("inf_count") != 0
        ):
            raise RuntimeError("Invalid social feature stage")
        require_files(social_root, list(social["output_files"]))
        with np.load(social_root / "social_features.npz") as payload:
            for name in payload.files:
                values = np.asarray(payload[name])
                if not np.issubdtype(values.dtype, np.number) or not np.isfinite(values).all():
                    raise RuntimeError(f"Invalid social feature NPZ array: {name}")
        social_feature_count = int(social["social_feature_count"])
        social_stage_validation = "stage-managed"
    elif social_root.is_dir():
        social_stage_validation = "unmanaged-input-not-validated"

    l1_root = stages / "behavior_l1"
    l1 = load_json(l1_root / "l1_summary.json")
    if l1.get("frame_count") != args.expected_frames or l1.get("union_segment_count", 0) < 1:
        raise RuntimeError("Invalid L1 frame or segment count")
    require_files(l1_root, list(l1["output_files"]))

    initial_root = stages / "behavior_l2_init"
    initial = load_json(initial_root / "l2_initial_summary.json")
    if initial.get("success") is not True:
        raise RuntimeError("L2 initialization did not report success")
    for modality, summary in initial["modalities"].items():
        if summary.get("empty_classes"):
            raise RuntimeError(f"L2 initialization has empty {modality} classes")
        require_files(initial_root, [f"l2_initial_{modality}.npz"])

    aca_root = stages / "behavior_l2_aca"
    aca = load_json(aca_root / "l2_summary.json")
    if aca.get("success") is not True or aca.get("frame_count") != args.expected_frames:
        raise RuntimeError("ACA did not converge over the expected frame count")
    for modality, summary in aca["modalities"].items():
        if (
            summary.get("converged") is not True
            or summary.get("empty_class_stop") is not False
            or summary.get("cluster_count_observed") != args.expected_l2_clusters
        ):
            raise RuntimeError(f"Invalid converged ACA modality: {modality}")
    require_files(aca_root, list(aca["output_files"]))

    rows = list(csv.DictReader((aca_root / "l2_segments.csv").open(encoding="utf-8")))
    starts = np.asarray([int(row["start_frame"]) for row in rows], dtype=np.int64)
    ends = np.asarray([int(row["end_frame"]) for row in rows], dtype=np.int64)
    if (
        not rows
        or starts[0] != 0
        or ends[-1] != args.expected_frames
        or np.any(ends <= starts)
        or not np.array_equal(ends[:-1], starts[1:])
    ):
        raise RuntimeError("L2 segments are not positive and contiguous over all frames")

    map_root = stages / "behavior_map"
    mapping = load_json(map_root / "behavior_summary.json")
    if (
        mapping.get("frame_count") != args.expected_frames
        or mapping.get("module_count") != len(rows)
        or mapping.get("nan_count") != 0
        or mapping.get("cluster_count", 0) < 1
    ):
        raise RuntimeError("Invalid behavior map frame/module/cluster summary")
    require_files(map_root, list(mapping["output_files"]))
    similarity = np.load(map_root / "dtak_similarity.npy")
    expected_shape = (len(rows), len(rows))
    if (
        similarity.shape != expected_shape
        or not np.isfinite(similarity).all()
        or not np.allclose(similarity, similarity.T)
        or not np.allclose(np.diag(similarity), 1.0)
    ):
        raise RuntimeError("Invalid DTAK similarity matrix")

    result = {
        "success": True,
        "frame_count": args.expected_frames,
        "social_feature_count": social_feature_count,
        "social_stage_validation": social_stage_validation,
        "l1_segment_count": int(l1["union_segment_count"]),
        "l2_segment_count": len(rows),
        "l2_cluster_count": args.expected_l2_clusters,
        "behavior_cluster_count": int(mapping["cluster_count"]),
        "transition_edge_count": int(mapping["transition_edge_count"]),
        "dtak_shape": list(similarity.shape),
        "parameter_scope": mapping["parameter_scope"],
    }
    output = args.output_dir / "behavior_validation.json"
    temporary = output.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(result, indent=2), encoding="utf-8")
    temporary.replace(output)
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
