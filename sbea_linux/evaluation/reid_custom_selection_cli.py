"""自定义动物ReID的valid-only选模命令行实现。"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402

from .reid_custom_selection import build_custom_reid_selection_report


def build_parser() -> argparse.ArgumentParser:
    """构造解析器，供安装后的CLI结构测试复用而不启动评价。"""

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--candidate",
        action="append",
        required=True,
        help="重复传入NAME=/absolute/evaluation_summary.json",
    )
    parser.add_argument("--minimum-macro-top1", type=float, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    candidates = []
    for value in args.candidate:
        if "=" not in value:
            raise ValueError("--candidate必须是NAME=/absolute/evaluation_summary.json")
        name, path = value.split("=", 1)
        summary_path = Path(path)
        if not summary_path.is_absolute():
            raise ValueError(f"ReID评价摘要必须是绝对路径: {summary_path}")
        candidates.append((name, summary_path))
    report = build_custom_reid_selection_report(
        candidates, minimum_macro_top1=args.minimum_macro_top1
    )
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    csv_path = output_dir / "reid_valid_candidates.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "rank",
                "name",
                "macro_top1_accuracy",
                "top1_accuracy",
                "top3_accuracy",
                "checkpoint",
            ],
        )
        writer.writeheader()
        for rank, candidate in enumerate(report["candidates"], start=1):
            writer.writerow(
                {
                    "rank": rank,
                    "name": candidate["name"],
                    **candidate["metrics"],
                    "checkpoint": candidate["checkpoint"],
                }
            )

    names = [candidate["name"] for candidate in report["candidates"]]
    values = [
        candidate["metrics"]["macro_top1_accuracy"]
        for candidate in report["candidates"]
    ]
    figure, axis = plt.subplots(figsize=(10, 6), constrained_layout=True)
    colors = [
        "tab:green" if name == report["selected_name"] else "tab:blue"
        for name in names
    ]
    axis.bar(range(len(names)), values, color=colors)
    axis.axhline(
        report["minimum_macro_top1"],
        color="tab:red",
        linestyle="--",
        label="Required valid macro Top-1",
    )
    axis.set_xticks(range(len(names)), names, rotation=15, ha="right")
    axis.set_ylim(0, 1)
    axis.set_ylabel("Macro Top-1 accuracy")
    axis.set_title(
        "ReID valid-only selection | "
        f"quality_passed={report['quality_passed']} | test_used=False"
    )
    axis.grid(axis="y", alpha=0.25)
    axis.legend()
    chart_path = output_dir / "reid_valid_selection.png"
    figure.savefig(chart_path, dpi=170)
    plt.close(figure)
    chart = cv2.imread(str(chart_path), cv2.IMREAD_COLOR)
    if chart is None or chart.size == 0:
        raise RuntimeError(f"ReID选模图无法解码: {chart_path}")

    (output_dir / "selected_checkpoint.txt").write_text(
        report["selected_checkpoint"] + "\n", encoding="utf-8"
    )
    report["output_files"] = [
        csv_path.name,
        chart_path.name,
        "selected_checkpoint.txt",
    ]
    report_path = output_dir / "selection_report.json"
    temporary = report_path.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    os.replace(temporary, report_path)
    print(json.dumps(report, ensure_ascii=False))
    return 0 if report["quality_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
