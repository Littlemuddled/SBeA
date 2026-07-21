"""独立复核 COCA 数据集的图像、RLE、bbox 与遮挡诊断。

本模块不信任生成器写出的 ``success`` 字段，而是重新解码全部 JPEG、RLE 和诊断
NPZ。它既可用于公开数据回归，也适用于自定义会话的训练前质量门禁。
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from pycocotools import mask as mask_util


def _load_json(path: Path) -> dict[str, Any]:
    """读取非空 JSON mapping，缺失或类型错误立即失败。"""

    if not path.is_file() or path.stat().st_size == 0:
        raise FileNotFoundError(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"JSON 根节点必须是 mapping: {path}")
    return payload


def _encoded_rle(rle: dict[str, Any]) -> dict[str, Any]:
    """把 JSON 中的字符串 counts 转回 pycocotools 需要的 ASCII bytes。"""

    encoded = dict(rle)
    if isinstance(encoded.get("counts"), str):
        encoded["counts"] = encoded["counts"].encode("ascii")
    return encoded


def audit_split(
    *,
    dataset_root: Path,
    split: str,
    generated: dict[str, Any],
    reference: dict[str, Any],
) -> dict[str, Any]:
    """逐张复核一个 split，并与冻结参考数据的 clip 长度分布对比。"""

    videos = generated.get("videos")
    annotations = generated.get("annotations")
    if not isinstance(videos, list) or not videos:
        raise ValueError(f"COCA {split} 没有视频条目")
    if not isinstance(annotations, list) or not annotations:
        raise ValueError(f"COCA {split} 没有标注条目")

    reference_lengths = Counter(int(video["length"]) for video in reference["videos"])
    generated_lengths = Counter(int(video["length"]) for video in videos)
    if generated_lengths != reference_lengths or len(videos) != len(reference["videos"]):
        raise AssertionError(
            f"COCA {split} clip 数量或长度分布与参考数据不同: "
            f"{generated_lengths} != {reference_lengths}"
        )
    if len(annotations) != 2 * len(videos):
        raise AssertionError(f"COCA {split} 每个 clip 必须恰好包含两只动物")

    videos_by_id = {int(video["id"]): video for video in videos}
    if len(videos_by_id) != len(videos):
        raise AssertionError(f"COCA {split} 存在重复 video id")
    annotations_by_video: dict[int, list[dict[str, Any]]] = defaultdict(list)
    minimum_mask_area = float("inf")
    rle_count = 0
    for annotation in annotations:
        video_id = int(annotation["video_id"])
        if video_id not in videos_by_id:
            raise AssertionError(f"COCA {split} 标注引用未知 video id: {video_id}")
        length = int(videos_by_id[video_id]["length"])
        segmentations = annotation.get("segmentations")
        areas = annotation.get("areas")
        boxes = annotation.get("bboxes")
        if not isinstance(segmentations, list) or len(segmentations) != length:
            raise AssertionError(f"COCA {split} RLE 长度错误: video={video_id}")
        if not isinstance(areas, list) or len(areas) != length:
            raise AssertionError(f"COCA {split} area 长度错误: video={video_id}")
        if not isinstance(boxes, list) or len(boxes) != length:
            raise AssertionError(f"COCA {split} bbox 长度错误: video={video_id}")
        for frame_index, rle in enumerate(segmentations):
            if not isinstance(rle, dict):
                raise AssertionError(f"COCA {split} 含空 RLE")
            encoded = _encoded_rle(rle)
            area = float(mask_util.area(encoded))
            box = np.asarray(boxes[frame_index], dtype=np.float64)
            if not np.isfinite(area) or area <= 0:
                raise AssertionError(f"COCA {split} 含空或非有限掩码")
            if not np.isclose(area, float(areas[frame_index]), rtol=0, atol=1e-9):
                raise AssertionError(f"COCA {split} RLE 面积与声明值不一致")
            expected_box = np.asarray(mask_util.toBbox(encoded), dtype=np.float64)
            if box.shape != (4,) or not np.allclose(box, expected_box, rtol=0, atol=1e-9):
                raise AssertionError(f"COCA {split} bbox 与 RLE 几何不一致")
            minimum_mask_area = min(minimum_mask_area, area)
            rle_count += 1
        annotations_by_video[video_id].append(annotation)
    if any(len(items) != 2 for items in annotations_by_video.values()):
        raise AssertionError(f"COCA {split} 每个 video 的动物数不是 2")

    image_root = dataset_root / split / "JPEGImages"
    expected_images: list[tuple[Path, tuple[int, int]]] = []
    for video in videos:
        names = video.get("file_names")
        if not isinstance(names, list) or len(names) != int(video["length"]):
            raise AssertionError(f"COCA {split} file_names 长度错误")
        shape = (int(video["height"]), int(video["width"]))
        expected_images.extend((image_root / str(name), shape) for name in names)
    expected_paths = [path for path, _ in expected_images]
    if len(set(expected_paths)) != len(expected_paths):
        raise AssertionError(f"COCA {split} 重复使用输出 JPEG 路径")
    if set(image_root.rglob("*.jpg")) != set(expected_paths):
        raise AssertionError(f"COCA {split} JPEG 清单存在缺失或陈旧文件")

    decoded_shapes: Counter[tuple[int, int, int]] = Counter()
    for path, expected_shape in expected_images:
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(path)
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None or image.size == 0:
            raise RuntimeError(f"COCA {split} JPEG 无法解码: {path}")
        if image.shape[:2] != expected_shape:
            raise RuntimeError(
                f"COCA {split} JPEG 尺寸错误: {path}, "
                f"{image.shape[:2]} != {expected_shape}"
            )
        decoded_shapes[tuple(map(int, image.shape))] += 1
    return {
        "clip_count": len(videos),
        "frame_count": len(expected_paths),
        "decoded_image_count": len(expected_paths),
        "annotation_count": len(annotations),
        "rle_count": rle_count,
        "minimum_mask_area": minimum_mask_area,
        "clip_length_distribution": {
            str(key): value for key, value in sorted(generated_lengths.items())
        },
        "decoded_image_shapes": {
            "x".join(map(str, key)): value for key, value in sorted(decoded_shapes.items())
        },
    }


def audit_clip_diagnostics(
    *,
    dataset_root: Path,
    summary: dict[str, Any],
    generated_by_split: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """重算每个诊断 NPZ 的遮挡关系，并逐像素核对导出的 YTVOS RLE。"""

    diagnostics = summary["clip_diagnostics"]
    clip_root = dataset_root / "diagnostics" / "clips"
    inventory = sorted(clip_root.glob("*.npz"))
    if len(inventory) != len(diagnostics):
        raise AssertionError("COCA 诊断 NPZ 数量不完整")

    annotations_by_split: dict[str, dict[int, list[dict[str, Any]]]] = {}
    for split, payload in generated_by_split.items():
        grouped: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for annotation in payload["annotations"]:
            grouped[int(annotation["video_id"])].append(annotation)
        for values in grouped.values():
            values.sort(key=lambda item: int(item["id"]))
        annotations_by_split[split] = grouped

    next_video_id = {split: 1 for split in generated_by_split}
    seen_paths: set[Path] = set()
    minimum_visible = float("inf")
    minimum_full = float("inf")
    minimum_fraction = float("inf")
    maximum_overlap = 0
    total_overlap_frames = 0
    maximum_middle_overlap = 0
    maximum_center_jump = 0.0
    rle_comparisons = 0

    for diagnostic in diagnostics:
        source_name = str(diagnostic["source_name"])
        clip_index = int(diagnostic["clip_index"])
        path = clip_root / f"{source_name}_clip_{clip_index:04d}.npz"
        if path in seen_paths or not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(f"COCA 诊断文件缺失或重复: {path}")
        seen_paths.add(path)
        with np.load(path, allow_pickle=False) as archive:
            visible = np.asarray(archive["visible_masks"], dtype=bool)
            full = np.asarray(archive["full_masks"], dtype=bool)
            centers = np.asarray(archive["centers_xy"], dtype=np.float64)
            overlap = np.asarray(archive["overlap_pixels"], dtype=np.int64)

        length = int(diagnostic["frame_count"])
        if visible.shape != full.shape or visible.shape[:2] != (length, 2):
            raise ValueError(f"COCA 可见/完整掩码形状错误: {path}")
        if centers.shape != (length, 2, 2) or overlap.shape != (length,):
            raise ValueError(f"COCA 中心或遮挡数组形状错误: {path}")
        if np.any(visible & ~full) or np.any(visible.sum(axis=1) > 1):
            raise AssertionError(f"COCA 可见掩码几何关系错误: {path}")
        if not np.array_equal(visible.any(axis=1), full.any(axis=1)):
            raise AssertionError(f"COCA 可见掩码没有覆盖完整掩码并集: {path}")

        visible_pixels = visible.sum(axis=(2, 3))
        full_pixels = full.sum(axis=(2, 3))
        if np.any(visible_pixels <= 0) or np.any(full_pixels <= 0):
            raise AssertionError(f"COCA 诊断含空动物掩码: {path}")
        recomputed_overlap = (full.sum(axis=1) > 1).sum(axis=(1, 2)).astype(np.int64)
        if not np.array_equal(overlap, recomputed_overlap) or not np.any(overlap > 0):
            raise AssertionError(f"COCA overlap_pixels 错误或没有遮挡: {path}")

        jumps = np.linalg.norm(np.diff(centers, axis=0), axis=2)
        center_jump = float(jumps.max()) if jumps.size else 0.0
        middle_overlap = int(overlap[length // 2])
        visible_fractions = visible_pixels / full_pixels
        exact = {
            "visible_mask_pixels_min": int(visible_pixels.min()),
            "overlap_frame_count": int((overlap > 0).sum()),
            "maximum_overlap_pixels": int(overlap.max()),
            "middle_frame_overlap_pixels": middle_overlap,
        }
        if any(int(diagnostic[key]) != value for key, value in exact.items()):
            raise AssertionError(f"COCA 诊断摘要与 NPZ 不一致: {path}")
        if not np.isclose(
            float(diagnostic["maximum_center_jump_px"]), center_jump, rtol=0, atol=1e-9
        ) or not np.isclose(
            float(diagnostic["visible_to_full_ratio_min"]),
            float(visible_fractions.min()),
            rtol=0,
            atol=1e-12,
        ):
            raise AssertionError(f"COCA 轨迹或可见比例摘要不一致: {path}")

        target_splits = diagnostic.get("target_splits")
        if not isinstance(target_splits, list) or not target_splits:
            raise ValueError(f"COCA target_splits 无效: {path}")
        for split in target_splits:
            video_id = next_video_id[split]
            annotations = annotations_by_split[split].get(video_id)
            if annotations is None or len(annotations) != 2:
                raise AssertionError(f"COCA 诊断无法映射到 {split}/{video_id}")
            for animal, annotation in enumerate(annotations):
                for frame_index, rle in enumerate(annotation["segmentations"]):
                    decoded = np.asarray(mask_util.decode(_encoded_rle(rle)), dtype=bool)
                    if not np.array_equal(decoded, visible[frame_index, animal]):
                        raise AssertionError(
                            f"COCA RLE 与诊断掩码不同: {split}/{video_id}/"
                            f"{animal}/{frame_index}"
                        )
                    rle_comparisons += 1
            next_video_id[split] += 1

        minimum_visible = min(minimum_visible, int(visible_pixels.min()))
        minimum_full = min(minimum_full, int(full_pixels.min()))
        minimum_fraction = min(minimum_fraction, float(visible_fractions.min()))
        maximum_overlap = max(maximum_overlap, int(overlap.max()))
        total_overlap_frames += int((overlap > 0).sum())
        maximum_middle_overlap = max(maximum_middle_overlap, middle_overlap)
        maximum_center_jump = max(maximum_center_jump, center_jump)

    if set(inventory) != seen_paths:
        raise AssertionError("COCA 诊断目录含陈旧 NPZ")
    for split, payload in generated_by_split.items():
        if next_video_id[split] - 1 != len(payload["videos"]):
            raise AssertionError(f"COCA 诊断没有消费完 {split} 的全部视频")
    aggregates = {
        "visible_mask_pixels_min": int(minimum_visible),
        "overlap_frame_count": total_overlap_frames,
        "maximum_overlap_pixels": maximum_overlap,
        "middle_frame_overlap_pixels": maximum_middle_overlap,
    }
    if any(int(summary[key]) != value for key, value in aggregates.items()):
        raise AssertionError("COCA 聚合摘要与诊断文件不一致")
    if not np.isclose(
        float(summary["maximum_center_jump_px"]), maximum_center_jump, rtol=0, atol=1e-9
    ) or not np.isclose(
        float(summary["visible_to_full_ratio_min"]), minimum_fraction, rtol=0, atol=1e-12
    ):
        raise AssertionError("COCA 聚合轨迹或可见比例不一致")
    configured_fraction = float(summary["minimum_visible_mask_fraction_configured"])
    if configured_fraction < 0.05 or minimum_fraction < configured_fraction:
        raise AssertionError("COCA 可见比例没有通过配置门禁")
    return {
        "clip_npz_count": len(seen_paths),
        "minimum_visible_mask_pixels": int(minimum_visible),
        "minimum_full_mask_pixels": int(minimum_full),
        "minimum_visible_to_full_ratio": minimum_fraction,
        "configured_minimum_visible_to_full_ratio": configured_fraction,
        "overlap_frame_count": total_overlap_frames,
        "maximum_overlap_pixels": maximum_overlap,
        "maximum_middle_overlap_pixels": maximum_middle_overlap,
        "maximum_center_jump_px": maximum_center_jump,
        "rle_mask_pixel_comparison_count": rle_comparisons,
    }


def evaluate_coca_dataset(
    *,
    dataset_root: Path,
    reference_root: Path | None = None,
    output_root: Path | None = None,
) -> dict[str, Any]:
    """完整复核 COCA 数据集，并保存可供模型训练门禁读取的 JSON 报告。"""

    dataset_root = dataset_root.expanduser().resolve()
    reference_root = (
        dataset_root
        if reference_root is None
        else reference_root.expanduser().resolve()
    )
    summary = _load_json(dataset_root / "coca_summary.json")
    if summary.get("success") is not True:
        raise RuntimeError("COCA 生成摘要未成功")

    generated_by_split: dict[str, dict[str, Any]] = {}
    split_reports = {}
    for split in ("train", "valid", "test"):
        relative = Path("annotations") / f"instances_{split}_sub.json"
        generated = _load_json(dataset_root / relative)
        reference = _load_json(reference_root / relative)
        generated_by_split[split] = generated
        split_reports[split] = audit_split(
            dataset_root=dataset_root,
            split=split,
            generated=generated,
            reference=reference,
        )
    diagnostic_report = audit_clip_diagnostics(
        dataset_root=dataset_root,
        summary=summary,
        generated_by_split=generated_by_split,
    )

    visual_report: dict[str, Any] = {}
    for name in ("coca_split_preview.jpg", "coca_source_backgrounds.jpg"):
        path = dataset_root / name
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None or image.size == 0 or float(image.std()) <= 1.0:
            raise RuntimeError(f"COCA 可视化图片缺失、空白或无法解码: {path}")
        visual_report[name] = {
            "shape": list(map(int, image.shape)),
            "pixel_std": float(image.std()),
        }
    video_path = dataset_root / "coca_train_clip_preview.mp4"
    capture = cv2.VideoCapture(str(video_path))
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) if capture.isOpened() else 0
    ok, frame = capture.read() if capture.isOpened() else (False, None)
    capture.release()
    if frame_count < 1 or not ok or frame is None or float(frame.std()) <= 1.0:
        raise RuntimeError(f"COCA 预览视频缺失、空白或无法解码: {video_path}")
    visual_report[video_path.name] = {
        "frame_count": frame_count,
        "first_frame_shape": list(map(int, frame.shape)),
        "first_frame_std": float(frame.std()),
    }

    report = {
        "success": True,
        "dataset_root": str(dataset_root),
        "reference_root": str(reference_root),
        "source_mode": summary.get("source_mode"),
        "clip_count": int(summary.get("clip_count", 0)),
        "generated_frame_count": int(summary.get("generated_frame_count", 0)),
        "split_reports": split_reports,
        "diagnostic_report": diagnostic_report,
        "visuals": visual_report,
    }
    if output_root is not None:
        output_root = output_root.expanduser().resolve()
        output_root.mkdir(parents=True, exist_ok=True)
        (output_root / "coca_evaluation.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    return report
