#!/usr/bin/env python3
"""比较valid选中VisTR与作者模型在同一外部test集上的结果。"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import cv2
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt

from sbea_linux.evaluation.vistr_selection import compare_vistr_external_test


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate-summary", type=Path, required=True)
    parser.add_argument("--author-summary", type=Path, required=True)
    parser.add_argument("--selection-report", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--minimum-reference-fraction", type=float, default=1.0)
    parser.add_argument(
        "--maximum-area-median-relative-deviation", type=float, default=0.2
    )
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    if not path.is_file() or path.stat().st_size == 0:
        raise FileNotFoundError(f"缺少非空JSON: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"JSON根节点必须是映射: {path}")
    return payload


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    os.replace(temporary, path)


def write_metrics_csv(report: dict[str, Any], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["metric", "candidate", "author", "candidate_to_author_ratio"],
        )
        writer.writeheader()
        for key in (
            "mean_matched_iou",
            "mean_matched_dice",
            "recall_iou50",
            "recall_iou75",
            "matched_area_ratio_median",
            "empty_prediction_count",
        ):
            candidate = float(report["candidate_metrics"][key])
            author = float(report["author_metrics"][key])
            writer.writerow(
                {
                    "metric": key,
                    "candidate": candidate,
                    "author": author,
                    "candidate_to_author_ratio": (
                        candidate / author if author != 0 else None
                    ),
                }
            )


def write_chart(report: dict[str, Any], path: Path) -> None:
    keys = (
        "mean_matched_iou",
        "mean_matched_dice",
        "recall_iou50",
        "recall_iou75",
    )
    candidate = [report["candidate_metrics"][key] for key in keys]
    author = [report["author_metrics"][key] for key in keys]
    x = list(range(len(keys)))
    figure, axis = plt.subplots(figsize=(12, 6), constrained_layout=True)
    axis.bar([value - 0.19 for value in x], candidate, width=0.38, label="candidate")
    axis.bar([value + 0.19 for value in x], author, width=0.38, label="author")
    axis.set_xticks(x, keys, rotation=15, ha="right")
    axis.set_ylim(0, max(1.0, max(candidate + author) * 1.12))
    axis.set_ylabel("score")
    axis.set_title(
        "VisTR external test comparison | "
        f"quality_passed={report['quality_passed']} | test_used_for_selection=False"
    )
    axis.grid(axis="y", alpha=0.25)
    axis.legend()
    figure.savefig(path, dpi=170)
    plt.close(figure)
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None or image.size == 0 or float(image.std()) <= 1:
        raise RuntimeError(f"VisTR外部test图表不可解码或为空: {path}")


def main() -> int:
    args = parse_args()
    for name in (
        "candidate_summary",
        "author_summary",
        "selection_report",
        "output_root",
    ):
        setattr(args, name, getattr(args, name).resolve())
    selection = load_json(args.selection_report)
    if selection.get("quality_passed") is not True:
        raise RuntimeError("外部test只能在valid质量门禁通过后执行")
    if selection.get("selection_split") != "valid":
        raise RuntimeError("VisTR checkpoint不是只用valid选出")
    if selection.get("test_used_for_selection") is not False:
        raise RuntimeError("VisTR selection报告声明test参与选模")

    report = compare_vistr_external_test(
        candidate_summary=load_json(args.candidate_summary),
        author_summary=load_json(args.author_summary),
        minimum_reference_fraction=args.minimum_reference_fraction,
        maximum_area_median_relative_deviation=(
            args.maximum_area_median_relative_deviation
        ),
    )
    report.update(
        {
            "candidate_summary": str(args.candidate_summary),
            "candidate_summary_sha256": sha256(args.candidate_summary),
            "author_summary": str(args.author_summary),
            "author_summary_sha256": sha256(args.author_summary),
            "selection_report": str(args.selection_report),
            "selection_report_sha256": sha256(args.selection_report),
        }
    )
    args.output_root.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_root / "vistr_external_test_metrics.csv"
    chart_path = args.output_root / "vistr_external_test_comparison.png"
    write_metrics_csv(report, csv_path)
    write_chart(report, chart_path)
    report["output_files"] = [
        "vistr_external_test_report.json",
        csv_path.name,
        chart_path.name,
    ]
    atomic_json(args.output_root / "vistr_external_test_report.json", report)
    print(json.dumps(report, ensure_ascii=False))
    return 0 if report["quality_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
