#!/usr/bin/env python3
"""社会视频ReID伪标签几何匹配、来源隔离和媒体产物回归。"""

from __future__ import annotations

import csv
import hashlib
import json
import shutil
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
from pycocotools import mask as mask_util
from scipy.io import savemat


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sbea_linux.data_tools.reid_pseudolabel import (  # noqa: E402
    LABEL_SOURCE,
    assemble_reid_pseudolabel_manifest,
    build_reid_pseudolabel_dataset,
)
from sbea_linux.evaluation.reid_pseudolabel import (  # noqa: E402
    validate_reid_pseudolabel_dataset,
)


def _rle(mask: np.ndarray) -> dict:
    value = mask_util.encode(np.asfortranarray(mask.astype(np.uint8)))
    value["counts"] = value["counts"].decode("ascii")
    return value


def _projection_matrices() -> np.ndarray:
    intrinsic = np.asarray(
        [[60.0, 0.0, 48.0], [0.0, 60.0, 48.0], [0.0, 0.0, 1.0]]
    )
    translations = (
        [0.0, 0.0, 0.0],
        [-0.55, 0.0, 0.0],
        [0.0, -0.45, 0.0],
        [-0.55, -0.45, 0.0],
    )
    return np.stack(
        [intrinsic @ np.c_[np.eye(3), np.asarray(value)] for value in translations]
    )


def _project(matrix: np.ndarray, point: np.ndarray) -> np.ndarray:
    value = matrix @ np.r_[point, 1.0]
    return value[:2] / value[2]


def _write_video_and_masks(
    root: Path,
    *,
    session: str,
    animal_ids: list[str],
    matrices: np.ndarray,
    frame_count: int,
) -> tuple[list[str], list[str], np.ndarray]:
    instance_orders = np.asarray(
        [[0, 1], [1, 0], [0, 1], [1, 0]], dtype=np.int64
    )
    videos: list[str] = []
    segmentations: list[str] = []
    writers = []
    masks_by_camera: list[list[list[dict]]] = [[] for _ in range(4)]
    for camera in range(4):
        video = root / f"{session}-camera-{camera}.avi"
        writer = cv2.VideoWriter(
            str(video), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (96, 96)
        )
        if not writer.isOpened():
            raise RuntimeError("测试视频编码器无法打开")
        videos.append(str(video))
        writers.append(writer)
    colors = ((40, 80, 230), (40, 220, 80))
    for frame_index in range(frame_count):
        points = (
            np.asarray([-0.65 + 0.02 * frame_index, -0.10, 4.0]),
            np.asarray([0.65 - 0.01 * frame_index, 0.35, 4.1]),
        )
        for camera in range(4):
            frame = np.full((96, 96, 3), 18 + camera * 3, dtype=np.uint8)
            identity_masks = []
            for identity_index, point in enumerate(points):
                coordinate = np.rint(_project(matrices[camera], point)).astype(int)
                mask = np.zeros((96, 96), dtype=np.uint8)
                cv2.circle(mask, tuple(coordinate), 6, 1, -1)
                cv2.circle(frame, tuple(coordinate), 6, colors[identity_index], -1)
                identity_masks.append(_rle(mask))
            writers[camera].write(frame)
            masks_by_camera[camera].append(
                [identity_masks[int(index)] for index in instance_orders[camera]]
            )
    for writer in writers:
        writer.release()
    for camera in range(4):
        path = root / f"{session}-camera-{camera}-correctedresult.json"
        path.write_text(
            json.dumps(
                {
                    "annotations": [
                        {"video_id": 1, "segmentations": masks_by_camera[camera]}
                    ]
                }
            ),
            encoding="utf-8",
        )
        segmentations.append(str(path))
    return videos, segmentations, instance_orders


def _base_manifest(root: Path, animal_ids: list[str]) -> Path:
    rows = []
    for split in ("train", "val"):
        for index, animal_id in enumerate(animal_ids):
            image = np.zeros((48, 48, 3), dtype=np.uint8)
            image[:, :, 0] = np.arange(48, dtype=np.uint8)[None, :]
            image[:, :, 1] = (index + 1) * 18
            image[:, :, 2] = 180 if split == "train" else 220
            path = root / "manual" / split / animal_id / "sample.jpg"
            path.parent.mkdir(parents=True, exist_ok=True)
            if not cv2.imwrite(str(path), image):
                raise RuntimeError(path)
            rows.append({"path": str(path), "label": animal_id, "split": split})
    manifest = root / "manual" / "manifest.csv"
    with manifest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["path", "label", "split"])
        writer.writeheader()
        writer.writerows(rows)
    return manifest


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="sbea-reid-pseudo-") as directory:
        root = Path(directory).resolve()
        matrices = _projection_matrices()
        calibration = root / "calibration.mat"
        # MATLAB发布格式为3x4xC。
        savemat(calibration, {"caliParams": {"cam_mat_all": matrices.transpose(1, 2, 0)}})
        all_animals = [f"A{index}" for index in range(1, 11)]
        sessions = []
        for pair_index in range(5):
            animals = all_animals[2 * pair_index : 2 * pair_index + 2]
            name = f"social-pair-{pair_index + 1}"
            session_root = root / name
            session_root.mkdir(parents=True)
            videos, masks, mapping = _write_video_and_masks(
                session_root,
                session=name,
                animal_ids=animals,
                matrices=matrices,
                frame_count=3,
            )
            identity_csv = session_root / "corrpredid.csv"
            with identity_csv.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                writer.writerow([0, 1])
                writer.writerows([animals] * 3)
            reference = session_root / "mapping_reference.npz"
            np.savez_compressed(reference, selected_mapping=np.repeat(mapping[None], 3, axis=0))
            sessions.append(
                {
                    "name": name,
                    "animal_ids": animals,
                    "videos": videos,
                    "segmentations": masks,
                    "calibration": str(calibration),
                    "calibration_format": "matlab_sbea",
                    "camera_matrix_order": [0, 1, 2, 3],
                    "identity_csv": str(identity_csv),
                    "mapping_reference_npz": str(reference),
                    "minimum_reference_mapping_accuracy": 1.0,
                }
            )
        plan = {
            "schema_version": 1,
            "label_source": LABEL_SOURCE,
            "animal_ids": all_animals,
            "base_manifest": str(_base_manifest(root, all_animals)),
            "frame_stride": 1,
            "image_size": 64,
            "minimum_mapping_margin_px": 0.1,
            "sessions": sessions,
        }
        output = root / "output"
        summary = build_reid_pseudolabel_dataset(plan, output)
        assert summary["success"] is True
        assert summary["manual_ground_truth"] is False
        assert summary["crop_count"] == 30
        assert summary["manifest"]["pseudolabel_train_count"] == 30
        assert summary["manifest"]["manual_validation_count"] == 10
        assert summary["manifest"]["external_20cm_used"] is False
        assert all(
            session["reference_validation"]["exact_mapping_accuracy"] == 1.0
            for session in summary["sessions"]
        )
        for path in summary["output_files"]:
            assert Path(path).is_file() and Path(path).stat().st_size > 0
        # 完成态再次调用必须验证同一契约并安全返回，不产生第二套标签。
        resumed = build_reid_pseudolabel_dataset(plan, output)
        assert resumed["contract_sha256"] == summary["contract_sha256"]
        validation = validate_reid_pseudolabel_dataset(
            output, minimum_pseudolabel_count=30
        )
        assert validation["success"] is True
        assert validation["decoded_image_count"] == 50
        assert validation["manual_validation_count"] == 10
        # 模拟NAS原参考丢失/不可读：恢复副本必须按登记SHA匹配，不能靠文件名替代。
        recovered_references = []
        unavailable_references = []
        for session in summary["sessions"]:
            original = Path(session["mapping_reference_fingerprint"]["path"])
            recovered = root / "recovered" / f"{session['name']}.npz"
            recovered.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(original, recovered)
            unavailable = original.with_suffix(".npz.unavailable")
            original.rename(unavailable)
            recovered_references.append(recovered)
            unavailable_references.append((original, unavailable))
        # 多个会话允许登记同一内容参考；CLI只需传一份同SHA恢复副本。
        unique_references = {}
        for path in recovered_references:
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            unique_references.setdefault(digest, path)
        recovered_references = list(unique_references.values())
        original_validation_path = output / "validation" / "validation_summary.json"
        original_validation_content = original_validation_path.read_bytes()
        recovered_validation_root = root / "recovered_validation"
        recovered_validation = validate_reid_pseudolabel_dataset(
            output,
            minimum_pseudolabel_count=30,
            mapping_reference_overrides=recovered_references,
            output_dir=recovered_validation_root,
        )
        assert len(recovered_validation["mapping_reference_overrides"]) == 5
        assert all(
            item["override_used"]
            for item in recovered_validation["mapping_reference_overrides"]
        )
        assert recovered_validation["validation_output_dir"] == str(
            recovered_validation_root
        )
        assert (recovered_validation_root / "validation_summary.json").is_file()
        assert original_validation_path.read_bytes() == original_validation_content
        wrong_reference = root / "recovered" / "wrong.npz"
        wrong_reference.write_bytes(b"not-the-registered-reference")
        try:
            validate_reid_pseudolabel_dataset(
                output,
                minimum_pseudolabel_count=30,
                mapping_reference_overrides=[*recovered_references, wrong_reference],
            )
        except RuntimeError:
            pass
        else:
            raise AssertionError("ReID伪标签验收器没有拒绝未登记SHA的参考副本")
        for original, unavailable in unavailable_references:
            unavailable.rename(original)
        assembled_root = root / "assembled"
        assembled = assemble_reid_pseudolabel_manifest(
            pseudolabel_root=output,
            base_manifest=Path(plan["base_manifest"]),
            output_root=assembled_root,
        )
        assert assembled["pseudolabel_root"] == str(output)
        assembled_validation = validate_reid_pseudolabel_dataset(
            assembled_root, minimum_pseudolabel_count=30
        )
        assert assembled_validation["pseudolabel_count"] == 30
        try:
            validate_reid_pseudolabel_dataset(
                output,
                minimum_pseudolabel_count=30,
                forbidden_input_roots=[root / "social-pair-1"],
            )
        except RuntimeError:
            pass
        else:
            raise AssertionError("ReID伪标签验收器没有拒绝禁止根目录中的输入")
    print(
        "REID_PSEUDOLABEL_DATASET_OK sessions=5 identities=10 crops=30 "
        "mapping_accuracy=1.0 external20cm=0 forbidden_root_rejected=1 "
        "reference_override=1 wrong_override_rejected=1"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
