"""Linux implementation of SBeA continuous occlusion copy-and-paste (COCA).

The released project exposes COCA only through ``generate_virtual_VIS.pyd``.
This module implements the paper-described contract: consecutive animal
instances are copied along smooth trajectories, pasted on an estimated
background, and visible masks are updated according to the occlusion order.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from pycocotools import mask as mask_util


@dataclass(frozen=True)
class CocaClip:
    frames: list[np.ndarray]
    visible_masks: np.ndarray
    full_masks: np.ndarray
    centers_xy: np.ndarray
    overlap_pixels: np.ndarray


@lru_cache(maxsize=8)
def _segmentation_frames(
    path_text: str, file_size: int, modification_ns: int
) -> list[list[dict[str, Any] | None]]:
    """按文件内容版本缓存RLE列表，正式2,000 clip生成时不重复解析同一大JSON。

    ``file_size``和``modification_ns``属于缓存键；输入被替换后不会继续读旧对象。返回值
    只读使用，调用方不能修改发布JSON在内存中的结构。
    """

    del file_size, modification_ns
    payload = json.loads(Path(path_text).read_text(encoding="utf-8"))
    try:
        frames = payload["annotations"][0]["segmentations"]
    except (KeyError, IndexError, TypeError) as exc:
        raise ValueError(f"Invalid SBeA segmentation JSON: {path_text}") from exc
    if not isinstance(frames, list):
        raise ValueError(f"SBeA segmentation frames must be a list: {path_text}")
    return frames


def decode_sbea_segmentations(path: Path, start: int, length: int) -> np.ndarray:
    path = path.expanduser().resolve()
    stat = path.stat()
    segmentations = _segmentation_frames(str(path), stat.st_size, stat.st_mtime_ns)

    selected = segmentations[start : start + length]
    if len(selected) != length or not selected:
        raise ValueError(f"Requested {length} masks at {start}, found {len(selected)}")
    animal_count = len(selected[0])
    if animal_count < 1 or any(len(frame) != animal_count for frame in selected):
        raise ValueError("Mask instance count is empty or changes between frames")
    decoded = []
    for frame_index, frame in enumerate(selected):
        masks = []
        for animal_index, rle in enumerate(frame):
            if rle is None:
                raise ValueError(f"Null mask at frame={frame_index}, animal={animal_index}")
            encoded = dict(rle)
            if isinstance(encoded["counts"], str):
                encoded["counts"] = encoded["counts"].encode("ascii")
            mask = mask_util.decode(encoded).astype(bool)
            if not mask.any():
                raise ValueError(f"Empty mask at frame={frame_index}, animal={animal_index}")
            masks.append(mask)
        decoded.append(masks)
    return np.asarray(decoded, dtype=bool)


def decode_sbea_segmentation_indices(path: Path, indices: list[int]) -> np.ndarray:
    """按任意递增索引读取mask，用于从完整来源会话估计无动物背景。"""

    path = path.expanduser().resolve()
    if not indices or indices != sorted(set(indices)) or indices[0] < 0:
        raise ValueError("Segmentation indices must be non-empty, unique, and sorted")
    stat = path.stat()
    segmentations = _segmentation_frames(str(path), stat.st_size, stat.st_mtime_ns)
    if indices[-1] >= len(segmentations):
        raise ValueError(
            f"Segmentation index {indices[-1]} exceeds {len(segmentations)} frames"
        )
    decoded = []
    animal_count = None
    for frame_index in indices:
        frame = segmentations[frame_index]
        if not isinstance(frame, list) or not frame:
            raise ValueError(f"Invalid segmentation frame at index={frame_index}")
        if animal_count is None:
            animal_count = len(frame)
        if len(frame) != animal_count:
            raise ValueError(f"Mask instance count changes at frame={frame_index}")
        masks = []
        for animal_index, rle in enumerate(frame):
            if rle is None:
                raise ValueError(
                    f"Null mask at frame={frame_index}, animal={animal_index}"
                )
            encoded = dict(rle)
            if isinstance(encoded["counts"], str):
                encoded["counts"] = encoded["counts"].encode("ascii")
            mask = mask_util.decode(encoded).astype(bool)
            if not mask.any():
                raise ValueError(
                    f"Empty mask at frame={frame_index}, animal={animal_index}"
                )
            masks.append(mask)
        decoded.append(masks)
    return np.asarray(decoded, dtype=bool)


def encode_mask(mask: np.ndarray) -> dict[str, Any]:
    encoded = mask_util.encode(np.asfortranarray(mask.astype(np.uint8)))
    return {"size": list(encoded["size"]), "counts": encoded["counts"].decode("ascii")}


def read_video_frames(path: Path, start: int, length: int) -> list[np.ndarray]:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"Cannot open video: {path}")
    capture.set(cv2.CAP_PROP_POS_FRAMES, start)
    frames = []
    for index in range(length):
        ok, frame = capture.read()
        if not ok:
            capture.release()
            raise RuntimeError(f"Cannot read frame {start + index}: {path}")
        frames.append(frame)
    capture.release()
    if len({frame.shape for frame in frames}) != 1:
        raise RuntimeError("Video dimensions change within the selected clip")
    return frames


def read_video_frame_indices(path: Path, indices: list[int]) -> list[np.ndarray]:
    """顺序扫描视频并只保留指定帧，避免为背景估计常驻整段视频。"""

    if not indices or indices != sorted(set(indices)) or indices[0] < 0:
        raise ValueError("Video indices must be non-empty, unique, and sorted")
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"Cannot open video: {path}")
    capture.set(cv2.CAP_PROP_POS_FRAMES, indices[0])
    selected = set(indices)
    frames: list[np.ndarray] = []
    for frame_index in range(indices[0], indices[-1] + 1):
        ok, frame = capture.read()
        if not ok:
            capture.release()
            raise RuntimeError(f"Cannot read frame {frame_index}: {path}")
        if frame_index in selected:
            frames.append(frame)
    capture.release()
    if len(frames) != len(indices):
        raise RuntimeError(f"Requested {len(indices)} indexed frames, read {len(frames)}")
    if len({frame.shape for frame in frames}) != 1:
        raise RuntimeError("Video dimensions change across sampled background frames")
    return frames


def estimate_background(frames: list[np.ndarray], masks: np.ndarray) -> np.ndarray:
    stack = np.stack(frames).astype(np.float32)
    union = masks.any(axis=1)
    channel_mask = np.repeat(union[..., None], stack.shape[-1], axis=-1)
    background = np.ma.median(np.ma.array(stack, mask=channel_mask), axis=0).filled(np.nan)
    fallback = np.median(stack, axis=0)
    missing = ~np.isfinite(background).all(axis=2)
    background[missing] = fallback[missing]
    background = np.clip(background, 0, 255).astype(np.uint8)
    persistent = union.all(axis=0).astype(np.uint8) * 255
    if persistent.any():
        background = cv2.inpaint(background, persistent, 5, cv2.INPAINT_TELEA)
    return background


def _crop_instance(frame: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ys, xs = np.nonzero(mask)
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    return frame[y0:y1, x0:x1].copy(), mask[y0:y1, x0:x1].copy()


def _smoothstep(value: np.ndarray) -> np.ndarray:
    return value * value * (3.0 - 2.0 * value)


def continuous_crossing_trajectories(
    frame_shape: tuple[int, int], animal_count: int, length: int,
    margin_fraction: float = 0.23, angle_offset: float = 0.0,
    bend_fraction: float = 0.07,
) -> np.ndarray:
    """Create smooth paths that enter a common social/occlusion zone."""
    if length < 3 or animal_count < 1:
        raise ValueError("COCA needs at least three frames and one animal")
    height, width = frame_shape
    center = np.asarray([width * 0.5, height * 0.5], dtype=np.float64)
    radius = min(height, width) * (0.5 - margin_fraction)
    progress = _smoothstep(np.linspace(0.0, 1.0, length))
    # 偶数帧clip原本可能从0.4直接跨到0.6，较小动物会完全错过共同遮挡区。
    # 强制一个真实中心时刻仍保持轨迹单调连续，同时保证COCA而不是普通平移粘贴。
    progress[length // 2] = 0.5
    trajectories = np.empty((length, animal_count, 2), dtype=np.float64)
    for animal in range(animal_count):
        angle = angle_offset + 2.0 * np.pi * animal / animal_count
        direction = np.asarray([np.cos(angle), np.sin(angle)])
        start = center + radius * direction
        end = center - radius * direction
        trajectories[:, animal] = start[None] * (1.0 - progress[:, None]) + end[None] * progress[:, None]
        # A small continuous perpendicular bend prevents perfectly artificial lines.
        perpendicular = np.asarray([-direction[1], direction[0]])
        trajectories[:, animal] += perpendicular * (
            bend_fraction * radius * np.sin(np.pi * progress)
        )[:, None]
    return trajectories


def synthesize_coca_clip(
    frames: list[np.ndarray], masks: np.ndarray, background: np.ndarray | None = None,
    rng: np.random.Generator | None = None,
    target_animal_count: int | None = None,
) -> CocaClip:
    if masks.ndim != 4 or masks.shape[0] != len(frames):
        raise ValueError("masks must have shape [frames, animals, height, width]")
    length, source_animal_count, height, width = masks.shape
    animal_count = source_animal_count if target_animal_count is None else target_animal_count
    if animal_count < 1:
        raise ValueError("target_animal_count must be positive")
    if source_animal_count != animal_count:
        if source_animal_count != 1:
            raise ValueError(
                "COCA can replicate a single-animal source, but cannot remap "
                f"{source_animal_count} source instances to {animal_count} targets"
            )
        # 官方公开COCA来源是单鼠视频。分割训练不需要身份外观差异，因此同一时刻的
        # 单鼠前景可以复制到多个独立轨迹；目标实例仍各自保存可见/full mask。
        masks = np.repeat(masks, animal_count, axis=1)
    if any(frame.shape[:2] != (height, width) for frame in frames):
        raise ValueError("Frame and mask dimensions differ")
    if background is None:
        background = estimate_background(frames, masks)
    if background.shape[:2] != (height, width):
        raise ValueError("Background dimensions differ")

    angle_offset = 0.0 if rng is None else float(rng.uniform(0.0, 2.0 * np.pi))
    bend_fraction = 0.07 if rng is None else float(rng.uniform(-0.10, 0.10))
    order_offset = 0 if rng is None else int(rng.integers(0, animal_count))
    centers = continuous_crossing_trajectories(
        (height, width), animal_count, length,
        angle_offset=angle_offset, bend_fraction=bend_fraction,
    )
    outputs: list[np.ndarray] = []
    full_masks = np.zeros_like(masks)
    visible_masks = np.zeros_like(masks)
    overlap_pixels = np.zeros(length, dtype=np.int64)
    for frame_index in range(length):
        canvas = background.copy()
        placed_images: list[tuple[np.ndarray, np.ndarray, int, int]] = []
        for animal in range(animal_count):
            patch, alpha = _crop_instance(frames[frame_index], masks[frame_index, animal])
            patch_h, patch_w = alpha.shape
            cx, cy = centers[frame_index, animal]
            x0 = int(round(cx - patch_w / 2))
            y0 = int(round(cy - patch_h / 2))
            x0 = int(np.clip(x0, 0, max(0, width - patch_w)))
            y0 = int(np.clip(y0, 0, max(0, height - patch_h)))
            x1, y1 = x0 + patch_w, y0 + patch_h
            full_masks[frame_index, animal, y0:y1, x0:x1] = alpha
            placed_images.append((patch, alpha, x0, y0))
        occupancy = full_masks[frame_index].sum(axis=0)
        overlap_pixels[frame_index] = int((occupancy > 1).sum())

        # Rotate front-to-back order over time; visible labels follow the actual paste order.
        order = np.roll(
            np.arange(animal_count), (frame_index + order_offset) % animal_count
        )
        for animal in order:
            patch, alpha, x0, y0 = placed_images[int(animal)]
            y1, x1 = y0 + alpha.shape[0], x0 + alpha.shape[1]
            region = canvas[y0:y1, x0:x1]
            region[alpha] = patch[alpha]
            canvas[y0:y1, x0:x1] = region
        covered = np.zeros((height, width), dtype=bool)
        for animal in order[::-1]:
            current = full_masks[frame_index, int(animal)] & ~covered
            visible_masks[frame_index, int(animal)] = current
            covered |= full_masks[frame_index, int(animal)]
        if any(not visible_masks[frame_index, animal].any() for animal in range(animal_count)):
            raise RuntimeError(f"COCA created an empty visible instance at frame {frame_index}")
        outputs.append(canvas)

    return CocaClip(outputs, visible_masks, full_masks, centers, overlap_pixels)


def ytvos_annotation(
    clip: CocaClip, split: str, video_id: int, category_name: str = "mouse"
) -> dict[str, Any]:
    length, animal_count, height, width = clip.visible_masks.shape
    names = [f"video_{video_id:04d}/{index:06d}.jpg" for index in range(length)]
    annotations = []
    for animal in range(animal_count):
        segmentations, areas, boxes = [], [], []
        for frame_index in range(length):
            encoded = encode_mask(clip.visible_masks[frame_index, animal])
            encoded_bytes = {**encoded, "counts": encoded["counts"].encode("ascii")}
            segmentations.append(encoded)
            areas.append(float(mask_util.area(encoded_bytes)))
            boxes.append(mask_util.toBbox(encoded_bytes).astype(float).tolist())
        annotations.append({
            "id": (video_id - 1) * animal_count + animal + 1,
            "video_id": video_id,
            "category_id": 1,
            "segmentations": segmentations,
            "areas": areas,
            "bboxes": boxes,
            "iscrowd": 0,
        })
    return {
        "videos": [{"id": video_id, "width": width, "height": height, "length": length,
                    "file_names": names}],
        "annotations": annotations,
        "categories": [{"id": 1, "name": category_name, "supercategory": "animal"}],
    }
