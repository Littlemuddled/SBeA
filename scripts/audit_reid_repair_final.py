#!/usr/bin/env python3
"""审计ReID修复模型的一次性跨会话结果并生成对照图。"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt

from sbea_linux.evaluation.reid_repair import build_reid_repair_final_report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--selection-report", type=Path, required=True)
    parser.add_argument("--candidate-summary", type=Path, required=True)
    parser.add_argument("--author-summary", type=Path, required=True)
    parser.add_argument("--expected-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--minimum-author-fraction", type=float, default=1.0)
    args = parser.parse_args()
    report = build_reid_repair_final_report(
        selection_report_path=args.selection_report,
        candidate_summary_path=args.candidate_summary,
        author_summary_path=args.author_summary,
        expected_manifest=args.expected_manifest,
        minimum_author_fraction=args.minimum_author_fraction,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    metric_names = ["macro_top1_accuracy", "top1_accuracy", "top3_accuracy"]
    positions = range(len(metric_names))
    figure, axis = plt.subplots(figsize=(10, 6), constrained_layout=True)
    axis.bar(
        [value - 0.18 for value in positions],
        [report["author_metrics"][name] for name in metric_names],
        0.36, label="Author checkpoint",
    )
    axis.bar(
        [value + 0.18 for value in positions],
        [report["candidate_metrics"][name] for name in metric_names],
        0.36, label="Selected repair candidate",
    )
    axis.set_xticks(list(positions), ["Macro Top-1", "Top-1", "Top-3"])
    axis.set_ylim(0, 1)
    axis.set_ylabel("accuracy")
    axis.set_title(
        "ReID one-shot cross-session gate | "
        f"quality_passed={report['quality_passed']}"
    )
    axis.grid(axis="y", alpha=0.25)
    axis.legend()
    chart = args.output_dir / "reid_cross_session_quality_gate.png"
    figure.savefig(chart, dpi=170)
    plt.close(figure)
    image = cv2.imread(str(chart))
    if image is None or image.size == 0:
        raise RuntimeError(f"ReID跨会话门禁图无法解码: {chart}")

    report["output_files"] = [str(chart)]
    report_path = args.output_dir / "reid_repair_final_report.json"
    temporary = report_path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, report_path)
    print(json.dumps(report, ensure_ascii=False))
    return 0 if report["quality_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())

