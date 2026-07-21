#!/usr/bin/env python3
"""只用时间隔离valid选择ReID修复方案，并生成人可读对比图。"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt

from sbea_linux.evaluation.reid_selection import build_reid_repair_selection_report


def _atomic_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def _write_outputs(report: dict, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "reid_repair_candidates.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "rank", "name", "checkpoint", "macro_top1_accuracy",
                "top1_accuracy", "top3_accuracy", "training_elapsed_seconds",
            ],
        )
        writer.writeheader()
        for rank, candidate in enumerate(report["candidates"], start=1):
            writer.writerow(
                {
                    "rank": rank,
                    "name": candidate["name"],
                    "checkpoint": candidate["checkpoint"],
                    "macro_top1_accuracy": candidate["metrics"]["macro_top1_accuracy"],
                    "top1_accuracy": candidate["metrics"]["top1_accuracy"],
                    "top3_accuracy": candidate["metrics"]["top3_accuracy"],
                    "training_elapsed_seconds": candidate["training_elapsed_seconds"],
                }
            )

    names = [candidate["name"] for candidate in report["candidates"]]
    values = [candidate["metrics"]["macro_top1_accuracy"] for candidate in report["candidates"]]
    figure, axis = plt.subplots(figsize=(11, 6), constrained_layout=True)
    colors = ["tab:green" if name == report["selected_name"] else "tab:blue" for name in names]
    axis.bar(range(len(names)), values, color=colors)
    axis.axhline(
        report["paper_temporal_macro_reference"], color="tab:red", linestyle="--",
        label="Paper temporal reference",
    )
    axis.axhline(
        report["author_valid_metrics"]["macro_top1_accuracy"],
        color="tab:orange", linestyle=":", label="Author checkpoint short-clip control",
    )
    if report["author_training_macro_reference"] is not None:
        axis.axhline(
            report["author_training_macro_reference"], color="tab:purple",
            linestyle="-.", label="Author released training-CSV valid best",
        )
    axis.set_xticks(range(len(names)), names, rotation=12, ha="right")
    axis.set_ylim(0, 1)
    axis.set_ylabel("macro Top-1 accuracy")
    axis.set_title(
        "ReID valid-only repair selection | "
        f"quality_passed={report['quality_passed']}"
    )
    axis.grid(axis="y", alpha=0.25)
    axis.legend()
    chart = output_dir / "reid_repair_selection.png"
    figure.savefig(chart, dpi=170)
    plt.close(figure)
    image = cv2.imread(str(chart))
    if image is None or image.size == 0:
        raise RuntimeError(f"ReID选模图无法解码: {chart}")

    curve_figure, curve_axes = plt.subplots(
        1, 2, figsize=(14, 5), constrained_layout=True
    )
    for candidate in report["candidates"]:
        history_path = Path(candidate["root"]) / "history.csv"
        if not history_path.is_file() or history_path.stat().st_size == 0:
            raise RuntimeError(f"ReID候选缺少训练曲线CSV: {history_path}")
        with history_path.open(newline="", encoding="utf-8") as handle:
            history = list(csv.DictReader(handle))
        if not history:
            raise RuntimeError(f"ReID候选训练曲线为空: {history_path}")
        epochs = [int(row["epoch"]) + 1 for row in history]
        curve_axes[0].plot(
            epochs,
            [float(row["val_accuracy"]) for row in history],
            label=candidate["name"],
        )
        curve_axes[1].plot(
            epochs,
            [float(row["train_loss"]) for row in history],
            label=candidate["name"],
        )
    curve_axes[0].set(
        title="ReID validation accuracy by epoch",
        xlabel="epoch",
        ylabel="Top-1",
        ylim=(0, 1),
    )
    curve_axes[1].set(
        title="ReID training loss by epoch",
        xlabel="epoch",
        ylabel="loss",
    )
    for axis in curve_axes:
        axis.grid(alpha=0.25)
        axis.legend(fontsize=8)
    curves = output_dir / "reid_repair_training_curves.png"
    curve_figure.savefig(curves, dpi=170)
    plt.close(curve_figure)
    curve_image = cv2.imread(str(curves))
    if curve_image is None or curve_image.size == 0:
        raise RuntimeError(f"ReID训练曲线汇总图无法解码: {curves}")

    report["output_files"] = [str(csv_path), str(chart), str(curves)]
    _atomic_json(output_dir / "selection_report.json", report)
    (output_dir / "selected_checkpoint.txt").write_text(
        report["selected_checkpoint"] + "\n", encoding="utf-8"
    )
    (output_dir / "selected_variant.txt").write_text(
        report["selected_name"] + "\n", encoding="utf-8"
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--variant", action="append", required=True,
        help="重复传入NAME=/absolute/variant/root",
    )
    parser.add_argument("--author-summary", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--paper-temporal-macro-reference", type=float, default=0.83256)
    parser.add_argument(
        "--author-training-audit", type=Path,
        help="作者60轮训练CSV审计报告；取50cm best_valid_top1作为正式valid控制",
    )
    parser.add_argument("--minimum-author-fraction", type=float, default=1.0)
    args = parser.parse_args()
    variants: list[tuple[str, Path]] = []
    for value in args.variant:
        if "=" not in value:
            raise ValueError("--variant必须是NAME=/absolute/root")
        name, raw_root = value.split("=", 1)
        root = Path(raw_root)
        if not root.is_absolute():
            raise ValueError(f"ReID候选目录必须是绝对路径: {raw_root}")
        variants.append((name, root))
    author_training_reference = None
    author_training_source = None
    if args.author_training_audit is not None:
        audit_path = args.author_training_audit.resolve()
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        if audit.get("success") is not True:
            raise RuntimeError("作者ReID训练CSV审计没有声明成功")
        matches = [row for row in audit.get("records", []) if row.get("name") == "50cm"]
        if len(matches) != 1:
            raise RuntimeError("作者ReID训练CSV审计必须有且只有一个50cm记录")
        author_training_reference = float(matches[0]["best_valid_top1"])
        author_training_source = str(audit_path)
    report = build_reid_repair_selection_report(
        variants,
        author_summary=args.author_summary,
        paper_temporal_macro_reference=args.paper_temporal_macro_reference,
        author_training_macro_reference=author_training_reference,
        author_training_reference_source=author_training_source,
        minimum_author_fraction=args.minimum_author_fraction,
    )
    _write_outputs(report, args.output_dir.resolve())
    print(json.dumps(report, ensure_ascii=False))
    return 0 if report["quality_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
