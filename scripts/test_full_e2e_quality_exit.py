#!/usr/bin/env python3
"""最终E2E审计必须把质量未达标传播为非零退出码。"""

from __future__ import annotations

import json
import csv
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy.io import savemat


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import audit_official_full_e2e as cli
from sbea_linux.evaluation.full_e2e import (
    _audit_behavior_consensus,
    _audit_behavior_map,
    _audit_stage_contracts,
    _compare_mat,
    _identity_csv_values,
    _load_resource_summary,
    _stage_root,
)


def _run(quality_passed: bool, root: Path) -> int:
    original_audit = cli.audit_full_e2e
    original_argv = sys.argv
    cli.audit_full_e2e = lambda **_: {
        "success": True,
        "quality_thresholds_passed": quality_passed,
    }
    sys.argv = [
        "audit_official_full_e2e.py",
        "--config",
        str(root / "config.yaml"),
        "--output-root",
        str(root / "output"),
    ]
    try:
        return cli.main()
    finally:
        cli.audit_full_e2e = original_audit
        sys.argv = original_argv


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="sbea-full-e2e-exit-") as temporary:
        root = Path(temporary)
        if _run(True, root) != 0:
            raise AssertionError("质量通过的最终E2E审计没有返回0")
        if _run(False, root) != 2:
            raise AssertionError("质量未达标的最终E2E审计没有返回2")
        expected_training_roots = {
            "yolact_pseudo": "yolact_pseudo",
            "yolact_dataset": "yolact_dataset",
            "yolact_train": "yolact_model",
            "coca_dataset": "coca_dataset",
            "vistr_train": "vistr_model",
            "reid_dataset": "reid_dataset",
            "reid_manifest": "reid_manifest",
            "reid_train": "reid_model",
            "dlc_dataset": "dlc_project",
            "dlc_train": "dlc_model",
        }
        for stage, directory in expected_training_roots.items():
            assert _stage_root(root, stage) == root / "training" / directory

        # 旧的非选模任务允许没有资源摘要；正式全量链缺失或失败时必须拒绝。
        assert _load_resource_summary(root, required=False) is None
        try:
            _load_resource_summary(root, required=True)
        except RuntimeError:
            pass
        else:
            raise AssertionError("正式全量链缺失资源摘要时没有失败")

        monitoring = root / "monitoring"
        monitoring.mkdir()
        summary = monitoring / "resource_summary.json"
        summary.write_text(json.dumps({"success": False}), encoding="utf-8")
        try:
            _load_resource_summary(root, required=True)
        except RuntimeError:
            pass
        else:
            raise AssertionError("资源摘要success=false时没有失败")
        summary.write_text(json.dumps({"success": True}), encoding="utf-8")
        assert _load_resource_summary(root, required=True) == {"success": True}

        coordinates = np.arange(24, dtype=np.float64).reshape(2, 2, 2, 3)
        mat = root / "id3d.mat"
        savemat(
            mat,
            {
                "coords3d": coordinates.reshape(2, -1),
                "name3d": np.asarray(["A1", "A2"], dtype=object),
            },
        )
        assert _compare_mat(mat, coordinates) == 0.0
        assert _compare_mat(mat, coordinates, expected_names=["A1", "A2"]) == 0.0
        savemat(
            mat,
            {
                "coords3d": coordinates.reshape(2, -1),
                "name3d": np.asarray(["A1", "wrong"], dtype=object),
            },
        )
        try:
            _compare_mat(mat, coordinates, expected_names=["A1", "A2"])
        except RuntimeError:
            pass
        else:
            raise AssertionError("id3d name3d身份名错配时没有失败")
        damaged = coordinates.reshape(2, -1).copy()
        damaged[0, 1] = np.nan
        savemat(mat, {"coords3d": damaged})
        try:
            _compare_mat(mat, coordinates)
        except RuntimeError:
            pass
        else:
            raise AssertionError("MAT/NPZ的NaN位置不一致时没有失败")

        identity_csv = root / "corrpredid.csv"
        with identity_csv.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow([0, 1])
            writer.writerows([["A1", "A2"], ["A2", "A1"]])
        parsed = _identity_csv_values(
            identity_csv,
            frame_count=2,
            animal_count=2,
        )
        assert parsed.tolist() == [["A1", "A2"], ["A2", "A1"]]
        identity_csv.write_text("0,1\nA1,A2\n", encoding="utf-8")
        try:
            _identity_csv_values(identity_csv, frame_count=2, animal_count=2)
        except RuntimeError:
            pass
        else:
            raise AssertionError("身份CSV缺帧时没有失败")

        behavior = root / "behavior_map"
        behavior.mkdir()
        np.save(behavior / "frame_embedding.npy", np.arange(12, dtype=float).reshape(6, 2))
        np.save(behavior / "module_embedding.npy", np.arange(6, dtype=float).reshape(3, 2))
        np.save(behavior / "dtak_similarity.npy", np.eye(3, dtype=float))
        with (behavior / "clusters.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(
                ["module", "start_frame", "end_frame", "embedding_x", "embedding_y", "cluster"]
            )
            writer.writerows([[0, 0, 2, 0, 1, 1], [1, 2, 4, 2, 3, 2], [2, 4, 6, 4, 5, 1]])
        with (behavior / "transition_edges.csv").open(
            "w", newline="", encoding="utf-8"
        ) as handle:
            writer = csv.writer(handle)
            writer.writerow(["source_cluster", "target_cluster", "transition_count"])
            writer.writerows([[1, 2, 1], [2, 1, 1]])
        (behavior / "behavior_summary.json").write_text(
            json.dumps(
                {
                    "frame_count": 6,
                    "module_count": 3,
                    "module_length_min": 2,
                    "module_length_max": 2,
                    "cluster_count": 2,
                    "cluster_sizes": {"1": 2, "2": 1},
                    "transition_edge_count": 2,
                    "nan_count": 0,
                }
            ),
            encoding="utf-8",
        )
        audited_behavior, audited_similarity = _audit_behavior_map(behavior, frame_count=6)
        assert audited_behavior["module_count"] == 3
        assert audited_similarity.shape == (3, 3)
        np.save(behavior / "dtak_similarity.npy", np.ones((2, 2), dtype=float))
        try:
            _audit_behavior_map(behavior, frame_count=6)
        except RuntimeError:
            pass
        else:
            raise AssertionError("DTAK矩阵维度错配时没有失败")

        consensus_root = root / "behavior_consensus"
        consensus_root.mkdir()
        coassignment = np.asarray(
            [[1.0, 0.2, 0.8], [0.2, 1.0, 0.1], [0.8, 0.1, 1.0]],
            dtype=float,
        )
        np.save(consensus_root / "consensus_coassignment.npy", coassignment)
        np.save(
            consensus_root / "consensus_embedding.npy",
            np.arange(6, dtype=float).reshape(3, 2),
        )
        np.savez_compressed(
            consensus_root / "consensus_labels.npz",
            module_labels=np.asarray([1, 2, 1], dtype=np.int64),
            frame_labels=np.asarray([1, 1, 2, 2, 1, 1], dtype=np.int64),
            starts=np.asarray([0, 2, 4], dtype=np.int64),
            ends=np.asarray([2, 4, 6], dtype=np.int64),
        )
        with (consensus_root / "clusters.csv").open(
            "w", newline="", encoding="utf-8"
        ) as handle:
            writer = csv.writer(handle)
            writer.writerow(
                ["module", "start_frame", "end_frame", "embedding_x", "embedding_y", "cluster"]
            )
            writer.writerows([[0, 0, 2, 0, 1, 1], [1, 2, 4, 2, 3, 2], [2, 4, 6, 4, 5, 1]])
        with (consensus_root / "transition_edges.csv").open(
            "w", newline="", encoding="utf-8"
        ) as handle:
            writer = csv.writer(handle)
            writer.writerow(["source_cluster", "target_cluster", "transition_count"])
            writer.writerows([[1, 2, 1], [2, 1, 1]])
        consensus_summary = {
            "success": True,
            "quality_passed": True,
            "method": "official_single_seed_DTAK_UMAP_density_watershed_coassignment_consensus",
            "dtak_replaced_by_dtw": False,
            "input_seed_count": 3,
            "input_seeds": [42, 43, 44],
            "frame_count": 6,
            "module_count": 3,
            "consensus_cluster_count": 2,
            "cluster_sizes": {"1": 2, "2": 1},
            "transition_edge_count": 2,
        }
        consensus_summary_path = consensus_root / "behavior_consensus_summary.json"
        consensus_summary_path.write_text(
            json.dumps(consensus_summary), encoding="utf-8"
        )
        audited_consensus = _audit_behavior_consensus(
            consensus_root, frame_count=6, expected_seeds=[42, 43, 44]
        )
        assert audited_consensus["consensus_cluster_count"] == 2
        asymmetric = coassignment.copy()
        asymmetric[0, 1] = 0.9
        np.save(consensus_root / "consensus_coassignment.npy", asymmetric)
        try:
            _audit_behavior_consensus(
                consensus_root, frame_count=6, expected_seeds=[42, 43, 44]
            )
        except RuntimeError:
            pass
        else:
            raise AssertionError("行为共识共指派矩阵不对称时没有失败")
        np.save(consensus_root / "consensus_coassignment.npy", coassignment)
        consensus_summary["dtak_replaced_by_dtw"] = True
        consensus_summary_path.write_text(
            json.dumps(consensus_summary), encoding="utf-8"
        )
        try:
            _audit_behavior_consensus(
                consensus_root, frame_count=6, expected_seeds=[42, 43, 44]
            )
        except RuntimeError:
            pass
        else:
            raise AssertionError("行为共识声明用普通DTW替代DTAK时没有失败")

        stage_root = root / "pipeline" / "stages" / "preflight"
        visual_root = stage_root / "visualizations"
        visual_root.mkdir(parents=True)
        (stage_root / "status.json").write_text(
            json.dumps({"success": True}), encoding="utf-8"
        )
        visual = visual_root / "sample.png"
        visual.write_bytes(b"nonempty-visual-placeholder")
        manifest = visual_root / "visualization_manifest.json"
        manifest.write_text(
            json.dumps({"success": True, "output_files": ["visualizations/sample.png"]}),
            encoding="utf-8",
        )
        stage_contract = _audit_stage_contracts(root / "pipeline", ["preflight"])
        assert stage_contract["declared_visual_file_count"] == 1
        outside = root / "outside.png"
        outside.write_bytes(b"nonempty-outside-placeholder")
        manifest.write_text(
            json.dumps({"success": True, "output_files": ["../../../outside.png"]}),
            encoding="utf-8",
        )
        try:
            _audit_stage_contracts(root / "pipeline", ["preflight"])
        except RuntimeError:
            pass
        else:
            raise AssertionError("可视化manifest路径逃逸时没有失败")

    print(
        "FULL_E2E_QUALITY_EXIT_OK pass=0 fail=2 resource_gate=passed "
        "artifact_content_gate=passed"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
