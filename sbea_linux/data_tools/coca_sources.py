"""COCA多会话数据源、片段采样和防泄漏契约。

官方发布包只提供Windows ``generate_virtual_VIS.pyd``，没有可以审计的Python数据
编排源码。本模块不实现像素合成算法；它只负责在合成前固定数据来源和split，确保
同一连续视频（包括复制或改名后的文件）不会同时进入train、valid和test。
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np


VALID_SPLITS = {"train", "valid", "test"}
_SAFE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")


@dataclass(frozen=True)
class CocaSource:
    """一个完整且只能属于单一split的连续视频会话。"""

    name: str
    split: str
    video: Path
    segmentation_json: Path
    video_start_frame: int
    segmentation_start_index: int
    source_frame_count: int
    valid_ranges: tuple[tuple[int, int], ...]
    sampling: str
    clip_stride: int | None
    clip_lengths: tuple[int, ...]
    random_seed: int
    video_sha256: str
    segmentation_sha256: str


@dataclass(frozen=True)
class CocaClipPlan:
    """一个合成clip读取源视频和mask时使用的确定性半开区间。"""

    source_index: int
    source_name: str
    split: str
    clip_index: int
    source_frame_start: int
    mask_frame_start: int
    length: int
    random_seed: int


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    """流式计算输入摘要，避免把长视频一次性读入内存。"""

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def split_indices(
    count: int, validation: float, test: float, seed: int
) -> dict[str, list[int]]:
    """旧单视频入口的帧区间split，仅保留回归和单clip烟测兼容。

    该函数保证区间索引不重叠，但无法消除同一连续会话的时间泄漏。正式任务必须使用
    :func:`load_coca_source_manifest`，由不同完整会话组成三个split。
    """

    if count == 1:
        return {"train": [0], "valid": [0], "test": [0]}
    if count < 3:
        raise ValueError("clip-count must be one (smoke only) or at least three")
    if validation <= 0 or test <= 0 or validation + test >= 1:
        raise ValueError("validation/test fractions must be positive and sum to less than one")
    valid_count = max(1, int(round(count * validation)))
    test_count = max(1, int(round(count * test)))
    while valid_count + test_count >= count:
        if valid_count >= test_count and valid_count > 1:
            valid_count -= 1
        elif test_count > 1:
            test_count -= 1
        else:
            raise ValueError("Cannot allocate non-empty train/valid/test splits")
    order = np.random.default_rng(seed).permutation(count).tolist()
    return {
        "valid": sorted(order[:valid_count]),
        "test": sorted(order[valid_count : valid_count + test_count]),
        "train": sorted(order[valid_count + test_count :]),
    }


def _resolve_path(value: Any, base: Path, field: str) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"COCA source {field} must be a non-empty path")
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = base / path
    path = path.resolve()
    if not path.is_file() or path.stat().st_size == 0:
        raise FileNotFoundError(f"COCA source {field} is missing or empty: {path}")
    return path


def _video_frame_count(path: Path) -> int:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"Cannot open COCA source video: {path}")
    count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    capture.release()
    if count < 1:
        raise RuntimeError(f"COCA source video has no frames: {path}")
    return count


def _segmentation_contract(
    path: Path, valid_ranges: tuple[tuple[int, int], ...] | None = None
) -> tuple[int, int]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    try:
        segmentations = payload["annotations"][0]["segmentations"]
    except (KeyError, IndexError, TypeError) as exc:
        raise ValueError(f"Invalid SBeA segmentation JSON: {path}") from exc
    if not isinstance(segmentations, list) or not segmentations:
        raise ValueError(f"SBeA segmentation JSON has no frames: {path}")
    selected_indices = (
        range(len(segmentations))
        if valid_ranges is None
        else (
            index
            for start, stop in valid_ranges
            for index in range(start, stop)
        )
    )
    animal_count: int | None = None
    for frame_index in selected_indices:
        if frame_index >= len(segmentations):
            raise ValueError(f"COCA valid range exceeds segmentation frames: {path}")
        frame = segmentations[frame_index]
        if animal_count is None:
            if not isinstance(frame, list) or not frame:
                raise ValueError(f"SBeA segmentation JSON has no valid instances: {path}")
            animal_count = len(frame)
        if not isinstance(frame, list) or len(frame) != animal_count:
            raise ValueError(
                f"Segmentation instance count changes at frame {frame_index}: {path}"
            )
        if any(not isinstance(item, dict) for item in frame):
            raise ValueError(f"Invalid RLE at frame {frame_index}: {path}")
    if animal_count is None:
        raise ValueError(f"SBeA segmentation JSON has no selected valid frames: {path}")
    return len(segmentations), animal_count


def _valid_ranges(raw: Any, source_name: str) -> tuple[tuple[int, int], ...] | None:
    if raw is None:
        return None
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"COCA source {source_name} valid_ranges must be a non-empty list")
    result: list[tuple[int, int]] = []
    previous_stop = 0
    for index, value in enumerate(raw):
        if not isinstance(value, list) or len(value) != 2:
            raise ValueError(f"COCA source {source_name} valid range #{index} is invalid")
        start, stop = int(value[0]), int(value[1])
        if start < previous_stop or stop <= start:
            raise ValueError(
                f"COCA source {source_name} valid ranges must be sorted and non-overlapping"
            )
        result.append((start, stop))
        previous_stop = stop
    return tuple(result)


def _clip_lengths(raw: dict[str, Any], defaults: dict[str, Any], seed: int) -> tuple[int, ...]:
    counts = raw.get("length_counts")
    if counts is not None:
        if not isinstance(counts, dict) or not counts:
            raise ValueError("COCA source length_counts must be a non-empty mapping")
        values: list[int] = []
        for length_text, count_value in counts.items():
            length, count = int(length_text), int(count_value)
            if length < 3 or count < 1:
                raise ValueError("COCA length_counts requires length>=3 and count>=1")
            values.extend([length] * count)
        rng = np.random.default_rng(seed)
        rng.shuffle(values)
        return tuple(values)

    count = int(raw.get("clip_count", defaults.get("clip_count", 1)))
    minimum = int(raw.get("clip_length_min", defaults.get("clip_length_min", 15)))
    maximum = int(raw.get("clip_length_max", defaults.get("clip_length_max", minimum)))
    if count < 1 or minimum < 3 or maximum < minimum:
        raise ValueError("COCA clips require count>=1 and 3<=length_min<=length_max")
    rng = np.random.default_rng(seed)
    return tuple(int(value) for value in rng.integers(minimum, maximum + 1, size=count))


def _build_plans(source_index: int, source: CocaSource) -> list[CocaClipPlan]:
    rng = np.random.default_rng(source.random_seed)
    lengths = source.clip_lengths
    maximum_length = max(lengths)
    if source.source_frame_count < maximum_length:
        raise ValueError(
            f"COCA source {source.name} has {source.source_frame_count} frames, "
            f"but a clip needs {maximum_length}"
        )
    available_ranges = source.valid_ranges or ((0, source.source_frame_count),)
    if source.sampling == "disjoint":
        stride = source.clip_stride or maximum_length
        if stride < maximum_length:
            raise ValueError(
                f"COCA source {source.name} disjoint stride must be >= maximum clip length"
            )
        offsets = []
        range_index = 0
        cursor = available_ranges[0][0]
        for length in lengths:
            while range_index < len(available_ranges):
                start, stop = available_ranges[range_index]
                cursor = max(cursor, start)
                if cursor + length <= stop:
                    offsets.append(cursor)
                    cursor += stride
                    break
                range_index += 1
                if range_index < len(available_ranges):
                    cursor = available_ranges[range_index][0]
            else:
                raise ValueError(
                    f"COCA source {source.name} has insufficient disjoint valid ranges "
                    f"for {len(lengths)} clips"
                )
    elif source.sampling == "with_replacement":
        if source.split != "train":
            raise ValueError(
                f"COCA {source.split} source {source.name} cannot sample with replacement"
            )
        starts_by_length: dict[int, np.ndarray] = {}
        offsets = []
        for length in lengths:
            if length not in starts_by_length:
                candidates = [
                    start
                    for range_start, range_stop in available_ranges
                    for start in range(range_start, range_stop - length + 1)
                ]
                if not candidates:
                    raise ValueError(
                        f"COCA source {source.name} has no valid range for length={length}"
                    )
                starts_by_length[length] = np.asarray(candidates, dtype=np.int64)
            offsets.append(int(rng.choice(starts_by_length[length])))
    else:
        raise ValueError(
            f"COCA source {source.name} sampling must be disjoint or with_replacement"
        )
    return [
        CocaClipPlan(
            source_index=source_index,
            source_name=source.name,
            split=source.split,
            clip_index=index,
            source_frame_start=source.video_start_frame + offset,
            mask_frame_start=source.segmentation_start_index + offset,
            length=length,
            random_seed=source.random_seed + index * 1009,
        )
        for index, (offset, length) in enumerate(zip(offsets, lengths))
    ]


def load_coca_source_manifest(
    path: Path, *, default_seed: int = 42
) -> tuple[list[CocaSource], list[CocaClipPlan], dict[str, Any]]:
    """读取并验证多会话manifest，所有检查均在创建输出目录之前完成。"""

    path = path.expanduser().resolve()
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or payload.get("version") != 1:
        raise ValueError("COCA source manifest requires version: 1")
    raw_sources = payload.get("sources")
    if not isinstance(raw_sources, list) or len(raw_sources) < 3:
        raise ValueError("COCA source manifest requires at least three source sessions")
    defaults = payload.get("defaults", {})
    if not isinstance(defaults, dict):
        raise ValueError("COCA source manifest defaults must be a mapping")

    sources: list[CocaSource] = []
    names: set[str] = set()
    video_hashes: dict[str, tuple[str, str]] = {}
    mask_hashes: dict[str, tuple[str, str]] = {}
    animal_count: int | None = None
    for index, raw in enumerate(raw_sources):
        if not isinstance(raw, dict):
            raise ValueError(f"COCA source #{index} must be a mapping")
        name = str(raw.get("name", ""))
        if not _SAFE_NAME.fullmatch(name) or name in names:
            raise ValueError(f"COCA source name is invalid or duplicated: {name!r}")
        names.add(name)
        split = "valid" if raw.get("split") == "val" else str(raw.get("split", ""))
        if split not in VALID_SPLITS:
            raise ValueError(f"COCA source {name} has invalid split: {split}")
        video = _resolve_path(raw.get("video"), path.parent, f"{name}.video")
        masks = _resolve_path(
            raw.get("segmentation_json"), path.parent, f"{name}.segmentation_json"
        )
        video_sha = sha256_file(video)
        mask_sha = sha256_file(masks)
        for digest, seen, kind in (
            (video_sha, video_hashes, "video"),
            (mask_sha, mask_hashes, "segmentation"),
        ):
            if digest in seen:
                other_name, other_split = seen[digest]
                raise ValueError(
                    f"COCA duplicate {kind} content: {other_name}/{other_split} and "
                    f"{name}/{split}"
                )
            seen[digest] = (name, split)

        video_start = int(raw.get("video_start_frame", 0))
        mask_start = int(raw.get("segmentation_start_index", 0))
        if video_start < 0 or mask_start < 0:
            raise ValueError(f"COCA source {name} starts must be non-negative")
        video_frames = _video_frame_count(video)
        ranges = _valid_ranges(raw.get("valid_ranges"), name)
        mask_ranges = (
            None
            if ranges is None
            else tuple((mask_start + start, mask_start + stop) for start, stop in ranges)
        )
        mask_frames, current_animals = _segmentation_contract(masks, mask_ranges)
        if animal_count is None:
            animal_count = current_animals
        elif current_animals != animal_count:
            raise ValueError("COCA animal count changes between source sessions")
        available = min(video_frames - video_start, mask_frames - mask_start)
        source_count = int(raw.get("source_frame_count", available))
        if source_count < 3 or source_count > available:
            raise ValueError(
                f"COCA source {name} source_frame_count={source_count}, available={available}"
            )
        if ranges is not None and (
            ranges[0][0] < 0 or ranges[-1][1] > source_count
        ):
            raise ValueError(
                f"COCA source {name} valid_ranges exceed source_frame_count={source_count}"
            )
        seed = int(raw.get("random_seed", default_seed + index * 100003))
        lengths = _clip_lengths(raw, defaults, seed)
        sampling = str(
            raw.get("sampling", "with_replacement" if split == "train" else "disjoint")
        )
        stride_value = raw.get("clip_stride", defaults.get("clip_stride"))
        source = CocaSource(
            name=name,
            split=split,
            video=video,
            segmentation_json=masks,
            video_start_frame=video_start,
            segmentation_start_index=mask_start,
            source_frame_count=source_count,
            valid_ranges=ranges or ((0, source_count),),
            sampling=sampling,
            clip_stride=None if stride_value is None else int(stride_value),
            clip_lengths=lengths,
            random_seed=seed,
            video_sha256=video_sha,
            segmentation_sha256=mask_sha,
        )
        sources.append(source)

    split_names = {
        split: [source.name for source in sources if source.split == split]
        for split in ("train", "valid", "test")
    }
    if any(not values for values in split_names.values()):
        raise ValueError(f"COCA source manifest must cover train/valid/test: {split_names}")
    plans = [
        plan
        for source_index, source in enumerate(sources)
        for plan in _build_plans(source_index, source)
    ]
    lengths = [plan.length for plan in plans]
    target_animal_count = int(payload.get("target_animal_count", animal_count))
    if target_animal_count < 1:
        raise ValueError("COCA target_animal_count must be positive")
    if animal_count not in (1, target_animal_count):
        raise ValueError(
            f"COCA cannot map source_animal_count={animal_count} to "
            f"target_animal_count={target_animal_count}"
        )
    resolved = {
        "version": 1,
        "manifest": str(path),
        "manifest_sha256": sha256_file(path),
        "source_animal_count": animal_count,
        "animal_count": target_animal_count,
        "source_count": len(sources),
        "clip_count": len(plans),
        "generated_frame_count": sum(lengths),
        "clip_length_min": min(lengths),
        "clip_length_max": max(lengths),
        "split_source_names": split_names,
        "split_clip_counts": {
            split: sum(plan.split == split for plan in plans)
            for split in ("train", "valid", "test")
        },
        "split_session_overlap": False,
        "sources": [
            {
                "name": source.name,
                "split": source.split,
                "video": str(source.video),
                "segmentation_json": str(source.segmentation_json),
                "video_sha256": source.video_sha256,
                "segmentation_sha256": source.segmentation_sha256,
                "source_frame_count": source.source_frame_count,
                "valid_ranges": [list(value) for value in source.valid_ranges],
                "valid_frame_count": sum(stop - start for start, stop in source.valid_ranges),
                "sampling": source.sampling,
                "clip_count": len(source.clip_lengths),
                "clip_length_min": min(source.clip_lengths),
                "clip_length_max": max(source.clip_lengths),
            }
            for source in sources
        ],
    }
    return sources, plans, resolved
