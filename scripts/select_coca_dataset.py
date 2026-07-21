#!/usr/bin/env python3
"""只按train分布选择通过结构和背景门禁的COCA数据版本。"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt

from sbea_linux.evaluation.coca_selection import build_coca_selection_report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--candidate", action="append", required=True, help="NAME=/absolute/dataset/root"
    )
    parser.add_argument("--author-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    return parser.parse_args()


def parse_candidate(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise ValueError(f"COCA candidate must be NAME=PATH: {value!r}")
    name, path = value.split("=", 1)
    if not name.strip() or not Path(path).is_absolute():
        raise ValueError(f"COCA candidate needs a name and absolute path: {value!r}")
    return name.strip(), Path(path)


def write_csv(report: dict, path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "name",
                "configured_minimum_visible_fraction",
                "observed_minimum_visible_fraction",
                "minimum_area",
                "q0001",
                "q01",
                "median",
                "ks_statistic",
                "q0001_log_deviation",
                "selected",
            ],
        )
        writer.writeheader()
        for item in report["candidates"]:
            writer.writerow(
                {
                    "name": item["name"],
                    "configured_minimum_visible_fraction": item[
                        "quality_contract"
                    ]["configured_minimum_visible_fraction"],
                    "observed_minimum_visible_fraction": item[
                        "quality_contract"
                    ]["observed_minimum_visible_fraction"],
                    "minimum_area": item["train_minimum_area"],
                    "q0001": item["train_quantiles"]["q0001"],
                    "q01": item["train_quantiles"]["q01"],
                    "median": item["train_quantiles"]["median"],
                    "ks_statistic": item["ks_statistic"],
                    "q0001_log_deviation": item["log_ratio_absolute_deviation"][
                        "q0001"
                    ],
                    "selected": item["name"] == report["selected_name"],
                }
            )


def write_chart(report: dict, arrays: dict[str, np.ndarray], path: Path) -> None:
    figure, axis = plt.subplots(figsize=(12, 7), constrained_layout=True)
    for name, values in arrays.items():
        ordered = np.sort(values)
        cdf = np.arange(1, ordered.size + 1, dtype=np.float64) / ordered.size
        width = 3 if name == report["selected_name"] else 2
        style = "--" if name == "author" else "-"
        axis.plot(ordered, cdf, label=name, linewidth=width, linestyle=style)
    axis.set_xscale("log")
    axis.set(
        xlabel="train visible mask area (pixels)",
        ylabel="CDF",
        title=(
            "COCA train-only dataset selection | "
            f"selected={report['selected_name']} | valid/test used=False"
        ),
    )
    axis.grid(alpha=0.25)
    axis.legend()
    figure.savefig(path, dpi=170)
    plt.close(figure)
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None or image.size == 0 or float(image.std()) <= 1:
        raise RuntimeError(f"COCA selection chart is blank or undecodable: {path}")


def main() -> int:
    args = parse_args()
    output_root = args.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    report, arrays = build_coca_selection_report(
        candidates=[parse_candidate(value) for value in args.candidate],
        author_root=args.author_root,
    )
    csv_path = output_root / "coca_dataset_candidates.csv"
    chart_path = output_root / "coca_dataset_train_cdf.png"
    report_path = output_root / "coca_dataset_selection_report.json"
    write_csv(report, csv_path)
    write_chart(report, arrays, chart_path)
    selected_root = Path(report["selected_dataset_root"])
    montage_copy = output_root / "selected_source_backgrounds.jpg"
    shutil.copy2(selected_root / "coca_source_backgrounds.jpg", montage_copy)
    if cv2.imread(str(montage_copy), cv2.IMREAD_COLOR) is None:
        raise RuntimeError("Selected COCA background montage cannot be decoded")
    (output_root / "selected_dataset_root.txt").write_text(
        str(selected_root) + "\n", encoding="utf-8"
    )
    link = output_root / "selected_dataset"
    if link.exists() or link.is_symlink():
        link.unlink()
    link.symlink_to(selected_root, target_is_directory=True)
    report["output_files"] = [
        report_path.name,
        csv_path.name,
        chart_path.name,
        montage_copy.name,
        "selected_dataset_root.txt",
        "selected_dataset",
    ]
    temporary = report_path.with_suffix(report_path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    os.replace(temporary, report_path)
    print(json.dumps(report, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
