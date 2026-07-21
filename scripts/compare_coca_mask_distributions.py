#!/usr/bin/env python3
"""比较Python COCA与作者公开COCA的mask面积分布并保存极端样本图。"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
from typing import Any

import cv2
import matplotlib
import numpy as np
from pycocotools import mask as mask_util

matplotlib.use("Agg")
from matplotlib import pyplot as plt


QUANTILES = (0.0, 0.001, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1.0)
SMALL_THRESHOLDS = (10, 50, 100, 250, 500)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate-root", type=Path, required=True)
    parser.add_argument("--author-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    if not path.is_file() or path.stat().st_size == 0:
        raise FileNotFoundError(f"缺少非空JSON: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"JSON根节点必须是映射: {path}")
    return payload


def annotation_path(root: Path, split: str) -> Path:
    return root / "annotations" / f"instances_{split}_sub.json"


def encode_rle(rle: dict[str, Any]) -> dict[str, Any]:
    encoded = dict(rle)
    if isinstance(encoded.get("counts"), str):
        encoded["counts"] = encoded["counts"].encode("ascii")
    return encoded


def collect(root: Path, split: str) -> tuple[np.ndarray, dict[str, Any], dict[str, Any]]:
    payload = load_json(annotation_path(root, split))
    videos = {int(item["id"]): item for item in payload["videos"]}
    records: list[dict[str, Any]] = []
    areas: list[float] = []
    null_segmentation_count = 0
    derived_area_count = 0
    annotation_frame_count = 0
    for annotation in payload["annotations"]:
        video_id = int(annotation["video_id"])
        video = videos[video_id]
        segmentations = annotation["segmentations"]
        declared_areas = annotation.get("areas")
        if not isinstance(declared_areas, list) or len(declared_areas) != len(segmentations):
            declared_areas = [None] * len(segmentations)
        for frame_index, (declared, rle) in enumerate(zip(declared_areas, segmentations)):
            annotation_frame_count += 1
            if rle is None:
                if declared not in (None, 0, 0.0):
                    raise ValueError(
                        f"COCA空RLE却声明正面积: {root} {split} "
                        f"video={video_id} frame={frame_index} area={declared}"
                    )
                null_segmentation_count += 1
                continue
            encoded = encode_rle(rle)
            decoded_area = float(mask_util.area(encoded))
            if declared is None:
                area = decoded_area
                derived_area_count += 1
            else:
                area = float(declared)
            if not np.isfinite(area) or area <= 0 or area != decoded_area:
                raise ValueError(
                    f"COCA面积无效或与RLE不一致: {root} {split} "
                    f"video={video_id} frame={frame_index}"
                )
            areas.append(area)
            records.append(
                {
                    "area": area,
                    "video_id": video_id,
                    "annotation_id": int(annotation["id"]),
                    "frame_index": frame_index,
                    "file_name": str(video["file_names"][frame_index]),
                    "rle": rle,
                }
            )
    values = np.asarray(areas, dtype=np.float64)
    if values.size == 0 or not np.isfinite(values).all() or np.any(values <= 0):
        raise ValueError(f"COCA {split}没有有效正面积mask: {root}")
    minimum = min(records, key=lambda item: item["area"])
    quantiles = np.quantile(values, QUANTILES)
    statistics = {
        "count": int(values.size),
        "annotation_frame_count": annotation_frame_count,
        "null_segmentation_count": null_segmentation_count,
        "null_segmentation_fraction": (
            null_segmentation_count / annotation_frame_count
        ),
        "derived_area_count": derived_area_count,
        "minimum": float(values.min()),
        "maximum": float(values.max()),
        "mean": float(values.mean()),
        "quantiles": {
            f"q{quantile:g}": float(value)
            for quantile, value in zip(QUANTILES, quantiles)
        },
        "small_mask_counts": {
            str(threshold): int((values < threshold).sum())
            for threshold in SMALL_THRESHOLDS
        },
        "small_mask_fractions": {
            str(threshold): float((values < threshold).mean())
            for threshold in SMALL_THRESHOLDS
        },
        "minimum_record": {
            key: value for key, value in minimum.items() if key != "rle"
        },
    }
    return values, minimum, statistics


def save_minimum_preview(
    *, root: Path, split: str, record: dict[str, Any], label: str, output: Path
) -> None:
    image_path = root / split / "JPEGImages" / record["file_name"]
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None or image.size == 0:
        raise RuntimeError(f"最小mask对应JPEG不可解码: {image_path}")
    mask = np.asarray(mask_util.decode(encode_rle(record["rle"])), dtype=bool)
    if mask.shape != image.shape[:2] or int(mask.sum()) != int(record["area"]):
        raise RuntimeError(f"最小mask与图像或声明面积不一致: {image_path}")
    overlay = image.copy()
    overlay[mask] = (0, 0, 255)
    rendered = cv2.addWeighted(image, 0.58, overlay, 0.42, 0)
    contours, _ = cv2.findContours(
        mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    cv2.drawContours(rendered, contours, -1, (0, 255, 255), 2)
    cv2.putText(
        rendered,
        f"{label} {split} min area={int(record['area'])} px",
        (12, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        rendered,
        f"video={record['video_id']} ann={record['annotation_id']} "
        f"frame={record['frame_index']}",
        (12, 55),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    if not cv2.imwrite(str(output), rendered):
        raise RuntimeError(f"无法写最小mask预览: {output}")
    decoded = cv2.imread(str(output), cv2.IMREAD_COLOR)
    if decoded is None or decoded.size == 0 or float(decoded.std()) <= 1:
        raise RuntimeError(f"最小mask预览不可解码或为空: {output}")


def write_summary_csv(report: dict[str, Any], path: Path) -> None:
    fields = [
        "split",
        "source",
        "count",
        "minimum",
        "q0.001",
        "q0.01",
        "q0.05",
        "q0.5",
        "mean",
        "null_segmentation_count",
        "null_segmentation_fraction",
        "derived_area_count",
        "fraction_lt_10",
        "fraction_lt_50",
        "fraction_lt_100",
        "fraction_lt_250",
        "fraction_lt_500",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for split, split_report in report["splits"].items():
            for source in ("candidate", "author"):
                item = split_report[source]
                writer.writerow(
                    {
                        "split": split,
                        "source": source,
                        "count": item["count"],
                        "minimum": item["minimum"],
                        "q0.001": item["quantiles"]["q0.001"],
                        "q0.01": item["quantiles"]["q0.01"],
                        "q0.05": item["quantiles"]["q0.05"],
                        "q0.5": item["quantiles"]["q0.5"],
                        "mean": item["mean"],
                        "null_segmentation_count": item[
                            "null_segmentation_count"
                        ],
                        "null_segmentation_fraction": item[
                            "null_segmentation_fraction"
                        ],
                        "derived_area_count": item["derived_area_count"],
                        **{
                            f"fraction_lt_{threshold}": item[
                                "small_mask_fractions"
                            ][str(threshold)]
                            for threshold in SMALL_THRESHOLDS
                        },
                    }
                )


def write_distribution_chart(
    arrays: dict[str, dict[str, np.ndarray]], path: Path
) -> None:
    figure, axes = plt.subplots(1, 3, figsize=(17, 5), constrained_layout=True)
    for axis, split in zip(axes, ("train", "valid", "test")):
        for source, color in (("candidate", "tab:blue"), ("author", "tab:red")):
            values = np.sort(arrays[split][source])
            cdf = np.arange(1, values.size + 1, dtype=np.float64) / values.size
            axis.plot(values, cdf, label=source, color=color, linewidth=2)
        axis.set_xscale("log")
        axis.set(title=split, xlabel="visible mask area (pixels)", ylabel="CDF")
        axis.grid(alpha=0.25)
        axis.legend()
    figure.suptitle("Python COCA vs author COCA visible-mask area distribution")
    figure.savefig(path, dpi=170)
    plt.close(figure)
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None or image.size == 0 or float(image.std()) <= 1:
        raise RuntimeError(f"COCA面积分布图不可解码或为空: {path}")


def main() -> int:
    args = parse_args()
    candidate_root = args.candidate_root.resolve()
    author_root = args.author_root.resolve()
    output_root = args.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "success": True,
        "candidate_root": str(candidate_root),
        "author_root": str(author_root),
        "splits": {},
    }
    arrays: dict[str, dict[str, np.ndarray]] = {}
    output_files: list[str] = []
    for split in ("train", "valid", "test"):
        candidate_values, candidate_minimum, candidate_stats = collect(
            candidate_root, split
        )
        author_values, author_minimum, author_stats = collect(author_root, split)
        arrays[split] = {"candidate": candidate_values, "author": author_values}
        report["splits"][split] = {
            "candidate": candidate_stats,
            "author": author_stats,
            "candidate_to_author_median_ratio": float(
                np.median(candidate_values) / np.median(author_values)
            ),
            "candidate_to_author_q01_ratio": float(
                np.quantile(candidate_values, 0.01)
                / np.quantile(author_values, 0.01)
            ),
        }
        for label, root, minimum in (
            ("candidate", candidate_root, candidate_minimum),
            ("author", author_root, author_minimum),
        ):
            name = f"minimum_mask_{split}_{label}.jpg"
            save_minimum_preview(
                root=root,
                split=split,
                record=minimum,
                label=label,
                output=output_root / name,
            )
            output_files.append(name)

    csv_name = "coca_mask_area_summary.csv"
    chart_name = "coca_mask_area_cdf.png"
    report_name = "coca_mask_area_report.json"
    write_summary_csv(report, output_root / csv_name)
    write_distribution_chart(arrays, output_root / chart_name)
    output_files.extend((csv_name, chart_name, report_name))
    report["output_files"] = output_files
    temporary = output_root / f"{report_name}.tmp"
    temporary.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    os.replace(temporary, output_root / report_name)
    print(json.dumps(report, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
