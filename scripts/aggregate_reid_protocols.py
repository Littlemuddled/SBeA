#!/usr/bin/env python3
"""聚合ReID时间切分和跨会话结果，并生成人可读对照图。"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt

from sbea_linux.evaluation.reid_protocols import (
    build_reid_protocol_report,
    validate_reid_protocol_result,
)
from sbea_linux.visualization.common import atomic_json, save_figure


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--experiment", action="append", required=True,
        help="重复传入NAME=/absolute/experiment/root",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    records = []
    for value in args.experiment:
        if "=" not in value:
            raise ValueError("--experiment格式必须是NAME=ROOT")
        name, root = value.split("=", 1)
        if not name.strip() or not Path(root).is_absolute():
            raise ValueError("ReID协议名称非空且ROOT必须绝对路径")
        records.append(validate_reid_protocol_result(name.strip(), Path(root)))
    report = build_reid_protocol_report(records)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "reid_protocol_metrics.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        fields = [
            "name", "split_policy", "image_count", "epochs",
            "training_elapsed_seconds", "top1_accuracy", "macro_top1_accuracy",
            "top3_accuracy", "mean_confidence",
        ]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for record in records:
            row = {key: record.get(key) for key in fields}
            row.update(record["metrics"])
            writer.writerow(row)
    names = [record["name"] for record in records]
    top1 = [record["metrics"]["macro_top1_accuracy"] for record in records]
    top3 = [record["metrics"]["top3_accuracy"] for record in records]
    positions = list(range(len(records)))
    figure, axis = plt.subplots(figsize=(12, 6), constrained_layout=True)
    axis.bar([value - 0.18 for value in positions], top1, 0.36, label="Macro Top-1")
    axis.bar([value + 0.18 for value in positions], top3, 0.36, label="Top-3")
    axis.axhline(
        report["paper_single_image_macro_accuracy_reference"], color="tab:red",
        linestyle="--", label="Paper single-image macro reference",
    )
    axis.set_xticks(positions, names)
    axis.set_ylim(0, 1)
    axis.set_ylabel("accuracy")
    axis.set_title("EfficientNet-B4 ReID protocol comparison")
    axis.grid(axis="y", alpha=0.25)
    axis.legend()
    chart = args.output_dir / "reid_protocol_comparison.png"
    save_figure(figure, chart)
    report["output_files"] = [str(csv_path), str(chart)]
    atomic_json(args.output_dir / "reid_protocol_report.json", report)
    print(json.dumps(report, ensure_ascii=False))
    return 0 if report["success"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
