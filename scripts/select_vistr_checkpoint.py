#!/usr/bin/env python3
"""逐epoch评价VisTR，只用valid选优并在通过作者门禁后运行一次test。"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import cv2
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt

from sbea_linux.evaluation.vistr_selection import (
    RANKING_KEYS,
    attach_vistr_external_test_results,
    build_vistr_selection_report,
    extract_vistr_metrics,
    vistr_selection_and_test_quality_passed,
    vistr_checkpoint_epoch,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--checkpoint-pattern", default="checkpoint_epoch_*.pth")
    parser.add_argument("--author-checkpoint", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--minimum-reference-fraction", type=float, default=1.0)
    parser.add_argument("--maximum-area-median-relative-deviation", type=float, default=0.2)
    parser.add_argument("--maximum-videos", type=int)
    parser.add_argument("--maximum-frames", type=int)
    parser.add_argument("--run-test", action="store_true")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def validate_image(path: Path) -> None:
    image = cv2.imread(str(path))
    if image is None or image.size == 0:
        raise RuntimeError(f"VisTR评价图片无法解码: {path}")


def validate_video(path: Path) -> None:
    capture = cv2.VideoCapture(str(path))
    ok, frame = capture.read()
    count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    capture.release()
    if not ok or frame is None or frame.size == 0 or count < 1:
        raise RuntimeError(f"VisTR评价视频无法解码: {path}")


def cached_summary(
    path: Path, *, checkpoint: Path, dataset_root: Path, split: str
) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        summary = json.loads(path.read_text(encoding="utf-8"))
        extract_vistr_metrics(summary, require_valid=split == "valid")
        if summary.get("split") != split:
            return None
        if Path(summary["checkpoint"]).resolve() != checkpoint.resolve():
            return None
        if Path(summary["dataset_root"]).resolve() != dataset_root.resolve():
            return None
        outputs = [path.parent / value for value in summary.get("output_files", [])]
        if len(outputs) < 3 or any(not value.is_file() or value.stat().st_size == 0 for value in outputs):
            return None
        images = [value for value in outputs if value.suffix.lower() in {".png", ".jpg", ".jpeg"}]
        videos = [value for value in outputs if value.suffix.lower() in {".mp4", ".avi"}]
        if not images or not videos:
            return None
        for image in images:
            validate_image(image)
        for video in videos:
            validate_video(video)
        return summary
    except (OSError, KeyError, ValueError, RuntimeError, json.JSONDecodeError):
        return None


def run_evaluation(
    *, args: argparse.Namespace, checkpoint: Path, split: str, output_dir: Path
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    summary_path = output_dir / "evaluation_summary.json"
    if not args.force:
        summary = cached_summary(
            summary_path, checkpoint=checkpoint,
            dataset_root=args.dataset_root, split=split,
        )
        if summary is not None:
            return summary, {"return_code": 0, "resumed": True, "log": str(output_dir / "evaluation.log")}
    output_dir.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable, str(args.repo / "scripts" / "evaluate_vistr_dataset.py"),
        "--repo", str(args.repo), "--checkpoint", str(checkpoint),
        "--dataset-root", str(args.dataset_root), "--split", split,
        "--output-root", str(output_dir), "--device", args.device,
    ]
    if args.maximum_videos is not None:
        command += ["--maximum-videos", str(args.maximum_videos)]
    if args.maximum_frames is not None:
        command += ["--maximum-frames", str(args.maximum_frames)]
    log = output_dir / "evaluation.log"
    with log.open("w", encoding="utf-8") as handle:
        completed = subprocess.run(
            command, cwd=args.repo, stdout=handle,
            stderr=subprocess.STDOUT, check=False,
        )
    run = {
        "return_code": completed.returncode, "resumed": False,
        "log": str(log), "command": command,
    }
    if completed.returncode != 0:
        return None, run
    summary = cached_summary(
        summary_path, checkpoint=checkpoint,
        dataset_root=args.dataset_root, split=split,
    )
    if summary is None:
        raise RuntimeError(f"VisTR评价返回0但摘要/图片/视频契约无效: {summary_path}")
    return summary, run


def run_evaluation_captured(
    *, args: argparse.Namespace, checkpoint: Path, split: str, output_dir: Path
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """执行评价并把可预期的I/O或产物契约错误转换成可审计记录。"""

    try:
        return run_evaluation(
            args=args, checkpoint=checkpoint, split=split, output_dir=output_dir
        )
    except (OSError, RuntimeError, ValueError) as error:
        return None, {
            "return_code": 3,
            "resumed": False,
            "log": str(output_dir / "evaluation.log"),
            "exception_type": type(error).__name__,
            "exception_message": str(error),
        }


def protocol(summary: dict[str, Any]) -> dict[str, Any]:
    return {
        key: summary.get(key)
        for key in ("dataset_root", "annotation", "frame_count", "target_instance_count")
    }


def write_csv(report: dict[str, Any], path: Path) -> None:
    fields = [
        "epoch", "checkpoint", "evaluation_success", "return_code",
        "mean_matched_iou", "mean_matched_dice", "recall_iou50", "recall_iou75",
        "matched_area_ratio_median", "empty_prediction_count",
        "confidence_saturation_rate_ge_0_99",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for item in report["candidates"]:
            row = {key: item.get(key) for key in fields}
            row.update(item.get("metrics") or {})
            row["return_code"] = item.get("run", {}).get("return_code")
            writer.writerow(row)


def write_chart(report: dict[str, Any], path: Path) -> None:
    successful = [item for item in report["candidates"] if item["evaluation_success"]]
    figure, axes = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)
    keys = (*RANKING_KEYS, "matched_area_ratio_median")
    for axis, key in zip(axes.flat, keys):
        epochs = [item["epoch"] for item in successful]
        values = [item["metrics"][key] for item in successful]
        if epochs:
            axis.plot(epochs, values, marker="o", linewidth=2, label="candidate valid")
        reference = report["author_valid_metrics"][key]
        axis.axhline(reference, color="tab:red", linestyle="--", label="author valid")
        if report["selected_epoch"] is not None:
            axis.axvline(report["selected_epoch"], color="tab:green", alpha=0.4)
        axis.set(title=key, xlabel="completed epoch", ylabel="metric")
        axis.grid(alpha=0.25)
        axis.legend()
    figure.suptitle(
        "VisTR valid-only checkpoint selection | "
        f"quality_passed={report['quality_passed']} | test_used_for_selection=False"
    )
    figure.savefig(path, dpi=160)
    plt.close(figure)
    validate_image(path)


def write_test_chart(report: dict[str, Any], path: Path) -> None:
    """保存valid选中候选与作者模型在同一test集上的人可读对比。"""

    comparison = report["test_comparison"]
    keys = (*RANKING_KEYS, "recall_iou75")
    candidate = [comparison["candidate_metrics"][key] for key in keys]
    author = [comparison["author_metrics"][key] for key in keys]
    positions = list(range(len(keys)))
    figure, axis = plt.subplots(figsize=(12, 6), constrained_layout=True)
    axis.bar(
        [value - 0.19 for value in positions], candidate, width=0.38,
        label="valid-selected candidate",
    )
    axis.bar(
        [value + 0.19 for value in positions], author, width=0.38,
        label="author checkpoint",
    )
    axis.set_xticks(positions, keys, rotation=15, ha="right")
    axis.set_ylim(0, max(1.0, max(candidate + author) * 1.12))
    axis.set_ylabel("score")
    axis.set_title(
        "VisTR one-shot test gate | "
        f"quality_passed={comparison['quality_passed']} | "
        "test_used_for_selection=False"
    )
    axis.grid(axis="y", alpha=0.25)
    axis.legend()
    figure.savefig(path, dpi=170)
    plt.close(figure)
    validate_image(path)


def main() -> int:
    args = parse_args()
    for name in ("repo", "checkpoint_dir", "author_checkpoint", "dataset_root", "output_root"):
        setattr(args, name, getattr(args, name).resolve())
    required = [
        args.repo / "scripts" / "evaluate_vistr_dataset.py",
        args.checkpoint_dir, args.author_checkpoint, args.dataset_root,
    ]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise RuntimeError(f"VisTR选优输入缺失: {missing}")
    checkpoints = sorted(
        args.checkpoint_dir.glob(args.checkpoint_pattern), key=vistr_checkpoint_epoch
    )
    if not checkpoints:
        raise RuntimeError("没有命名VisTR epoch checkpoint")
    if any(path.stat().st_size < 1_000_000 for path in checkpoints):
        raise RuntimeError("存在过小或空VisTR checkpoint")

    author_valid, author_run = run_evaluation(
        args=args, checkpoint=args.author_checkpoint, split="valid",
        output_dir=args.output_root / "valid" / "author_reference",
    )
    if author_valid is None:
        raise RuntimeError(f"作者VisTR valid控制失败: {author_run}")
    records = []
    for checkpoint in checkpoints:
        epoch = vistr_checkpoint_epoch(checkpoint)
        summary, run = run_evaluation(
            args=args, checkpoint=checkpoint, split="valid",
            output_dir=args.output_root / "valid" / f"epoch_{epoch:04d}",
        )
        records.append({
            "epoch": epoch, "checkpoint": str(checkpoint),
            "evaluation_success": summary is not None,
            "metrics": extract_vistr_metrics(summary, require_valid=True) if summary else None,
            "protocol": protocol(summary) if summary else None,
            "run": run,
        })
    report = build_vistr_selection_report(
        candidate_records=records,
        author_summary=author_valid,
        minimum_reference_fraction=args.minimum_reference_fraction,
        maximum_area_median_relative_deviation=args.maximum_area_median_relative_deviation,
    )
    report.update({
        "valid_quality_passed": report["quality_passed"],
        "author_checkpoint": str(args.author_checkpoint),
        "author_valid_run": author_run,
        "test_evaluation_requested": bool(args.run_test),
        "test_evaluation_attempted": False,
        "test_evaluation_performed": False,
        "test_comparison": None,
        "test_runs": None,
        "test_failure": None,
    })
    if args.run_test:
        if not report["quality_passed"]:
            report["test_refusal_reason"] = "valid quality gate did not pass"
        else:
            selected = Path(report["selected_checkpoint"])
            candidate_test, candidate_run = run_evaluation_captured(
                args=args, checkpoint=selected, split="test",
                output_dir=args.output_root / "test" / "selected_candidate",
            )
            author_test, author_test_run = run_evaluation_captured(
                args=args, checkpoint=args.author_checkpoint, split="test",
                output_dir=args.output_root / "test" / "author_reference",
            )
            attach_vistr_external_test_results(
                report,
                candidate_summary=candidate_test,
                author_summary=author_test,
                candidate_run=candidate_run,
                author_run=author_test_run,
                minimum_reference_fraction=args.minimum_reference_fraction,
                maximum_area_median_relative_deviation=(
                    args.maximum_area_median_relative_deviation
                ),
            )

    report["quality_passed"] = vistr_selection_and_test_quality_passed(
        report, test_required=args.run_test
    )

    args.output_root.mkdir(parents=True, exist_ok=True)
    write_csv(report, args.output_root / "valid_metrics.csv")
    write_chart(report, args.output_root / "valid_selection.png")
    if report["test_evaluation_performed"]:
        write_test_chart(report, args.output_root / "vistr_test_comparison.png")
    if report["selected_checkpoint"]:
        link = args.output_root / "selected_checkpoint.pth"
        if link.exists() or link.is_symlink():
            link.unlink()
        link.symlink_to(Path(report["selected_checkpoint"]))
        montage = (
            args.output_root / "valid" / f"epoch_{int(report['selected_epoch']):04d}"
            / "vistr_gt_prediction_montage.jpg"
        )
        if montage.is_file():
            shutil.copy2(montage, args.output_root / "selected_valid_montage.jpg")
    report["output_files"] = [
        "selection_report.json", "valid_metrics.csv", "valid_selection.png",
        *(["vistr_test_comparison.png"] if report["test_evaluation_performed"] else []),
        *(["selected_checkpoint.pth", "selected_valid_montage.jpg"] if report["selected_checkpoint"] else []),
    ]
    atomic_json(args.output_root / "selection_report.json", report)
    print(json.dumps(report, ensure_ascii=False))
    return 0 if report["quality_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
