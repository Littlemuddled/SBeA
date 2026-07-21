"""从显式会话划分的单鼠多视角视频构建自定义ReID裁剪数据。"""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import cv2
import numpy as np

from sbea_linux.provenance import canonical_sha256, fingerprint_file
from sbea_linux.reid import create_multiview_crop, load_segmentations


SAFE_NAME = re.compile(r"^[A-Za-z0-9_.-]+$")


def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def _valid_crop(path: Path, image_size: int) -> bool:
    if not path.is_file() or path.stat().st_size == 0:
        return False
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    return image is not None and image.shape[:2] == (image_size, image_size)


def fingerprint_custom_reid_inputs(
    videos: Sequence[Path], segmentations: Sequence[Path]
) -> dict[str, list[dict[str, Any]]]:
    """一次性计算会话输入指纹，供数据集级防泄漏检查和单会话契约复用。"""

    resolved_videos = [Path(path).resolve() for path in videos]
    resolved_segmentations = [Path(path).resolve() for path in segmentations]
    return {
        "videos": [fingerprint_file(path) for path in resolved_videos],
        "segmentations": [
            fingerprint_file(path) for path in resolved_segmentations
        ],
    }


def _validated_input_fingerprints(
    fingerprints: Mapping[str, Sequence[Mapping[str, Any]]],
    videos: Sequence[Path],
    segmentations: Sequence[Path],
) -> dict[str, list[dict[str, Any]]]:
    """校验预计算指纹确实对应当前绝对路径，避免跳过来源完整性检查。"""

    result: dict[str, list[dict[str, Any]]] = {}
    for kind, paths in (("videos", videos), ("segmentations", segmentations)):
        values = fingerprints.get(kind)
        if not isinstance(values, Sequence) or len(values) != len(paths):
            raise ValueError(f"ReID {kind} fingerprints do not match input count")
        checked: list[dict[str, Any]] = []
        for value, path in zip(values, paths):
            if not isinstance(value, Mapping):
                raise ValueError(f"Invalid ReID {kind} fingerprint entry")
            expected_path = Path(path).resolve().as_posix()
            sha256 = str(value.get("sha256", ""))
            if (
                str(value.get("path")) != expected_path
                or int(value.get("size_bytes", 0)) < 1
                or re.fullmatch(r"[0-9a-f]{64}", sha256) is None
            ):
                raise ValueError(
                    f"Invalid or mismatched ReID {kind} fingerprint for {expected_path}"
                )
            checked.append(dict(value))
        result[kind] = checked
    return result


def _write_montage(
    paths: Sequence[Path], output: Path, *, split: str, animal_id: str, record: str
) -> None:
    if not paths:
        raise RuntimeError("Cannot create a ReID montage from an empty session")
    indices = np.unique(np.linspace(0, len(paths) - 1, min(12, len(paths)), dtype=int))
    tiles = []
    for index in indices:
        image = cv2.imread(str(paths[int(index)]), cv2.IMREAD_COLOR)
        if image is None or image.size == 0:
            raise RuntimeError(f"Cannot decode ReID montage crop: {paths[int(index)]}")
        tile = image.copy()
        cv2.rectangle(tile, (0, 0), (tile.shape[1], 26), (0, 0, 0), -1)
        cv2.putText(
            tile,
            f"{split} {animal_id} {record} #{int(index)}",
            (5, 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        tiles.append(tile)
    columns = min(4, len(tiles))
    rows = []
    blank = np.zeros_like(tiles[0])
    for start in range(0, len(tiles), columns):
        row = tiles[start : start + columns]
        row += [blank] * (columns - len(row))
        rows.append(np.concatenate(row, axis=1))
    output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output), np.concatenate(rows, axis=0)):
        raise RuntimeError(f"Cannot write ReID montage: {output}")
    decoded = cv2.imread(str(output), cv2.IMREAD_COLOR)
    if decoded is None or decoded.size == 0:
        raise RuntimeError(f"Written ReID montage cannot be decoded: {output}")


def build_custom_reid_session(
    *,
    videos: Sequence[Path],
    segmentations: Sequence[Path],
    output_root: Path,
    record: str,
    animal_id: str,
    split: str,
    image_size: int = 224,
    frame_stride: int = 1,
    maximum_frames: int | None = None,
    video_start_frames: Sequence[int] | None = None,
    segmentation_start_indices: Sequence[int] | None = None,
    input_fingerprints: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
) -> dict[str, Any]:
    """构建一个完整单鼠session；绝不在函数内部拆分train/val/test。"""

    started = time.time()
    videos = [Path(path).resolve() for path in videos]
    segmentations = [Path(path).resolve() for path in segmentations]
    output_root = output_root.resolve()
    if split not in {"train", "val", "test"}:
        raise ValueError("ReID split must be train, val, or test")
    for name, value in (("record", record), ("animal_id", animal_id)):
        if not value or SAFE_NAME.fullmatch(value) is None:
            raise ValueError(f"ReID {name} must contain only letters, digits, dot, dash, underscore")
    if len(videos) < 2 or len(videos) != len(segmentations):
        raise ValueError("ReID session needs equal video/segmentation lists for at least two cameras")
    if image_size < 32 or frame_stride < 1:
        raise ValueError("ReID image_size must be >=32 and frame_stride positive")
    if maximum_frames is not None and maximum_frames < 1:
        raise ValueError("ReID maximum_frames must be positive or null")
    camera_count = len(videos)
    video_starts = list(video_start_frames or [0] * camera_count)
    segmentation_starts = list(segmentation_start_indices or [0] * camera_count)
    if (
        len(video_starts) != camera_count
        or len(segmentation_starts) != camera_count
        or any(value < 0 for value in video_starts + segmentation_starts)
    ):
        raise ValueError("ReID start lists must match camera count and be non-negative")

    input_fingerprints = (
        fingerprint_custom_reid_inputs(videos, segmentations)
        if input_fingerprints is None
        else _validated_input_fingerprints(
            input_fingerprints, videos, segmentations
        )
    )
    contract = {
        "record": record,
        "animal_id": animal_id,
        "split": split,
        "image_size": image_size,
        "frame_stride": frame_stride,
        "maximum_frames": maximum_frames,
        "video_start_frames": video_starts,
        "segmentation_start_indices": segmentation_starts,
        "input_fingerprints": input_fingerprints,
    }
    contract_sha256 = canonical_sha256(contract)
    summary_path = output_root / "summaries" / split / animal_id / f"{record}.json"
    if summary_path.is_file():
        previous = json.loads(summary_path.read_text(encoding="utf-8"))
        if previous.get("contract_sha256") != contract_sha256:
            raise RuntimeError(
                f"Refusing to reuse ReID crops with changed inputs/parameters: {summary_path}"
            )
    _atomic_json(
        summary_path,
        {
            "success": False,
            "contract_sha256": contract_sha256,
            "contract": contract,
            "failure_note": "Session is incomplete until success becomes true",
        },
    )

    masks = [load_segmentations(path) for path in segmentations]
    captures = [cv2.VideoCapture(str(path)) for path in videos]
    if not all(capture.isOpened() for capture in captures):
        for capture in captures:
            capture.release()
        raise RuntimeError("At least one ReID identity video cannot be opened")
    video_counts = [int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) for capture in captures]
    fps_values = [float(capture.get(cv2.CAP_PROP_FPS)) for capture in captures]
    if any(value <= 0 for value in fps_values) or max(fps_values) - min(fps_values) > 1e-3:
        raise RuntimeError(f"ReID session camera FPS values differ or are invalid: {fps_values}")
    available = [
        count - start for count, start in zip(video_counts, video_starts)
    ] + [
        len(items) - start for items, start in zip(masks, segmentation_starts)
    ]
    frame_count = min(available)
    if maximum_frames is not None:
        frame_count = min(frame_count, maximum_frames)
    if frame_count < 1:
        raise RuntimeError(f"No synchronized ReID frames are available: {available}")
    for capture, start in zip(captures, video_starts):
        capture.set(cv2.CAP_PROP_POS_FRAMES, start)

    selected_paths: list[Path] = []
    written = resumed = 0
    for local_index in range(frame_count):
        decoded = [capture.read() for capture in captures]
        if not all(ok and frame is not None for ok, frame in decoded):
            raise RuntimeError(f"Cannot decode synchronized ReID local frame {local_index}")
        if local_index % frame_stride:
            continue
        frame_rles = [
            items[start + local_index]
            for items, start in zip(masks, segmentation_starts)
        ]
        if any(len(values) != 1 or values[0] is None for values in frame_rles):
            raise RuntimeError(
                f"Single-mouse ReID session frame {local_index} must contain one mask per camera"
            )
        target = (
            output_root
            / split
            / animal_id
            / f"{record}_{local_index:06d}.jpg"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        if _valid_crop(target, image_size):
            resumed += 1
        else:
            crop = create_multiview_crop(
                [frame for _, frame in decoded], frame_rles, (image_size, image_size)
            )
            temporary = target.with_name(target.stem + ".part.jpg")
            if not cv2.imwrite(str(temporary), crop):
                raise RuntimeError(f"Cannot write temporary ReID crop: {temporary}")
            os.replace(temporary, target)
            written += 1
        selected_paths.append(target)
        if len(selected_paths) % 500 == 0:
            print(
                f"reid_record={record} split={split} selected={len(selected_paths)}",
                flush=True,
            )
    for capture in captures:
        capture.release()
    expected_count = (frame_count + frame_stride - 1) // frame_stride
    if len(selected_paths) != expected_count or any(
        not _valid_crop(path, image_size) for path in selected_paths
    ):
        raise RuntimeError("ReID session crop count or image validation failed")
    montage = (
        output_root
        / "visualizations"
        / split
        / animal_id
        / f"{record}_samples.jpg"
    )
    _write_montage(
        selected_paths, montage, split=split, animal_id=animal_id, record=record
    )
    summary = {
        "success": True,
        "contract_sha256": contract_sha256,
        "contract": contract,
        "split_policy": "one complete source session belongs to exactly one explicit split",
        "camera_count": camera_count,
        "source_video_frame_counts": video_counts,
        "fps": fps_values[0],
        "synchronized_frame_count": frame_count,
        "selected_frame_count": expected_count,
        "written_count": written,
        "resumed_count": resumed,
        "output_root": str(output_root),
        "crop_directory": str((output_root / split / animal_id).resolve()),
        "first_crop": str(selected_paths[0].resolve()),
        "last_crop": str(selected_paths[-1].resolve()),
        "visualization": str(montage.resolve()),
        "elapsed_seconds": time.time() - started,
        "output_files": [str(montage.resolve()), str(summary_path.resolve())],
    }
    _atomic_json(summary_path, summary)
    return summary


def build_custom_reid_dataset(
    *,
    sessions: Sequence[Mapping[str, Any]],
    camera_order: Sequence[str],
    expected_animal_ids: Sequence[str],
    output_root: Path,
    image_size: int = 224,
    frame_stride: int = 1,
    maximum_frames: int | None = None,
) -> dict[str, Any]:
    """构建全部ReID会话，并在写裁剪前拒绝跨split或重复来源内容。"""

    started = time.time()
    output_root = Path(output_root).resolve()
    camera_order = [str(value) for value in camera_order]
    animal_ids = [str(value) for value in expected_animal_ids]
    if len(camera_order) < 2 or len(set(camera_order)) != len(camera_order):
        raise ValueError("ReID camera_order needs at least two unique camera names")
    if len(animal_ids) < 2 or len(set(animal_ids)) != len(animal_ids):
        raise ValueError("ReID expected_animal_ids needs at least two unique identities")
    if not sessions:
        raise ValueError("ReID dataset requires at least one explicit session")

    prepared: list[dict[str, Any]] = []
    names: set[str] = set()
    # 同一长视频即使换了路径或session名字也不能再次进入数据集。这里按内容哈希，
    # 比只比较字符串路径更严格。mask也计算SHA用于断点契约，但不同视频的静态动物
    # 可能产生完全相同的RLE几何，因此不能仅凭mask内容相同就误判为图像泄漏。
    seen_video_content: dict[str, tuple[str, str, str]] = {}
    split_animals: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
    for raw_session in sessions:
        session = dict(raw_session)
        name = str(session.get("name", ""))
        animal_id = str(session.get("animal_id", ""))
        split = str(session.get("split", ""))
        cameras = session.get("cameras")
        if not name or SAFE_NAME.fullmatch(name) is None or name in names:
            raise ValueError(f"ReID session names must be unique safe names: {name!r}")
        names.add(name)
        if animal_id not in animal_ids:
            raise ValueError(f"Unknown ReID session animal_id: {animal_id}")
        if split not in split_animals:
            raise ValueError(f"Unknown ReID session split: {split}")
        if not isinstance(cameras, Mapping) or set(map(str, cameras)) != set(camera_order):
            raise ValueError(
                f"ReID session {name} cameras must exactly match {camera_order}"
            )
        split_animals[split].add(animal_id)
        ordered = [dict(cameras[camera]) for camera in camera_order]
        videos = [Path(item["video"]).resolve() for item in ordered]
        segmentations = [
            Path(item["segmentation_json"]).resolve() for item in ordered
        ]
        fingerprints = fingerprint_custom_reid_inputs(videos, segmentations)
        for camera, fingerprint in zip(camera_order, fingerprints["videos"]):
            sha256 = str(fingerprint["sha256"])
            owner = (name, split, camera)
            previous = seen_video_content.get(sha256)
            if previous is not None:
                raise RuntimeError(
                    "ReID source video content is reused across session/camera entries: "
                    f"sha256={sha256} owners={previous},{owner}"
                )
            seen_video_content[sha256] = owner
        prepared.append(
            {
                "name": name,
                "animal_id": animal_id,
                "split": split,
                "videos": videos,
                "segmentations": segmentations,
                "video_start_frames": [
                    int(item.get("video_start_frame", 0)) for item in ordered
                ],
                "segmentation_start_indices": [
                    int(item.get("segmentation_start_index", 0)) for item in ordered
                ],
                "image_size": int(session.get("image_size", image_size)),
                "frame_stride": int(session.get("frame_stride", frame_stride)),
                "maximum_frames": session.get("maximum_frames", maximum_frames),
                "input_fingerprints": fingerprints,
            }
        )

    required_animals = set(animal_ids)
    for split in ("train", "val"):
        missing = sorted(required_animals - split_animals[split])
        if missing:
            raise RuntimeError(f"ReID sessions are missing {split} identities: {missing}")
    if split_animals["test"]:
        missing = sorted(required_animals - split_animals["test"])
        if missing:
            raise RuntimeError(f"ReID sessions are missing test identities: {missing}")

    dataset_contract = {
        "camera_order": camera_order,
        "expected_animal_ids": animal_ids,
        "defaults": {
            "image_size": image_size,
            "frame_stride": frame_stride,
            "maximum_frames": maximum_frames,
        },
        "sessions": [
            {
                key: value
                for key, value in item.items()
                if key not in {"videos", "segmentations"}
            }
            | {
                "videos": [path.as_posix() for path in item["videos"]],
                "segmentations": [
                    path.as_posix() for path in item["segmentations"]
                ],
            }
            for item in prepared
        ],
    }
    contract_sha256 = canonical_sha256(dataset_contract)
    summary_path = output_root / "dataset_summary.json"
    if summary_path.is_file():
        previous = json.loads(summary_path.read_text(encoding="utf-8"))
        if previous.get("contract_sha256") != contract_sha256:
            raise RuntimeError(
                f"Refusing to reuse changed ReID dataset output: {summary_path}"
            )
    _atomic_json(
        summary_path,
        {
            "success": False,
            "contract_sha256": contract_sha256,
            "contract": dataset_contract,
            "failure_note": "Dataset is incomplete until success becomes true",
        },
    )

    session_summaries = []
    expected_crop_sizes: dict[Path, int] = {}
    for item in prepared:
        session_summary = build_custom_reid_session(
            videos=item["videos"],
            segmentations=item["segmentations"],
            output_root=output_root,
            record=item["name"],
            animal_id=item["animal_id"],
            split=item["split"],
            image_size=item["image_size"],
            frame_stride=item["frame_stride"],
            maximum_frames=item["maximum_frames"],
            video_start_frames=item["video_start_frames"],
            segmentation_start_indices=item["segmentation_start_indices"],
            input_fingerprints=item["input_fingerprints"],
        )
        session_summaries.append(session_summary)
        for local_index in range(session_summary["synchronized_frame_count"]):
            if local_index % item["frame_stride"] == 0:
                crop_path = (
                    output_root
                    / item["split"]
                    / item["animal_id"]
                    / f"{item['name']}_{local_index:06d}.jpg"
                ).resolve()
                expected_crop_sizes[crop_path] = item["image_size"]

    actual_crops = {
        path.resolve()
        for split in ("train", "val", "test")
        for path in (output_root / split).glob("*/*.jpg")
        if path.is_file()
    }
    expected_crops = set(expected_crop_sizes)
    if actual_crops != expected_crops:
        unexpected = sorted(map(str, actual_crops - expected_crops))[:5]
        missing = sorted(map(str, expected_crops - actual_crops))[:5]
        raise RuntimeError(
            f"ReID crop inventory mismatch; unexpected={unexpected}, missing={missing}"
        )
    if any(
        not _valid_crop(path, expected_crop_sizes[path]) for path in expected_crops
    ):
        raise RuntimeError("ReID dataset contains an invalid or undecodable crop")

    split_crop_counts = {
        split: sum(1 for path in expected_crops if path.parents[1].name == split)
        for split in ("train", "val", "test")
    }
    representative_files: list[Path] = []
    for value in session_summaries:
        representative_files.extend(
            [
                Path(value["first_crop"]),
                Path(value["last_crop"]),
                Path(value["visualization"]),
            ]
        )
    output_files = [
        path.resolve().relative_to(output_root).as_posix()
        for path in dict.fromkeys(representative_files)
    ]
    summary = {
        "success": True,
        "contract_sha256": contract_sha256,
        "contract": dataset_contract,
        "camera_count": len(camera_order),
        "camera_order": camera_order,
        "animal_count": len(animal_ids),
        "class_names": animal_ids,
        "session_count": len(prepared),
        "split_session_counts": {
            split: sum(item["split"] == split for item in prepared)
            for split in ("train", "val", "test")
        },
        "split_crop_counts": split_crop_counts,
        "crop_count": len(expected_crops),
        "session_summaries": session_summaries,
        "elapsed_seconds": time.time() - started,
        "output_files": output_files,
    }
    _atomic_json(summary_path, summary)
    return summary
