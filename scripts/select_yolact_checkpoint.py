#!/usr/bin/env python3
"""逐个评价YOLACT迭代断点，只用valid选优并与作者同协议基线比较。"""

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
import matplotlib.pyplot as plt

from sbea_linux.evaluation.yolact_selection import (
    GATE_KEYS,
    build_valid_selection_report,
    checkpoint_iteration,
    extract_yolact_metrics,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--checkpoint-pattern", default="checkpoint_iteration_*.pth")
    parser.add_argument("--author-checkpoint", type=Path, required=True)
    parser.add_argument("--valid-image-root", type=Path, required=True)
    parser.add_argument("--valid-annotation", type=Path, required=True)
    parser.add_argument("--test-image-root", type=Path)
    parser.add_argument("--test-annotation", type=Path)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--threshold", type=float, default=0.01)
    parser.add_argument("--maximum-detections", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--montage-count", type=int, default=12)
    parser.add_argument("--required-fraction", type=float, default=1.0)
    parser.add_argument(
        "--run-test",
        action="store_true",
        help="仅当valid门禁通过后，对选中候选和作者控制各运行一次test",
    )
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def validate_visual(path: Path) -> None:
    image = cv2.imread(str(path))
    if image is None or image.size == 0 or min(image.shape[:2]) < 16:
        raise RuntimeError(f"YOLACT评价可视化无法解码或为空: {path}")


def valid_cached_summary(
    summary_path: Path, *, checkpoint: Path, annotation: Path
) -> dict[str, Any] | None:
    if not summary_path.is_file():
        return None
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        extract_yolact_metrics(summary)
        if Path(summary["checkpoint"]).resolve() != checkpoint.resolve():
            return None
        if Path(summary["annotation"]).resolve() != annotation.resolve():
            return None
        for relative in summary.get("output_files", []):
            output = summary_path.parent / relative
            if not output.is_file() or output.stat().st_size == 0:
                return None
        validate_visual(summary_path.parent / "yolact_validation_gt_prediction_montage.jpg")
        return summary
    except (KeyError, OSError, ValueError, RuntimeError, json.JSONDecodeError):
        return None


def run_evaluation(
    *,
    args: argparse.Namespace,
    checkpoint: Path,
    image_root: Path,
    annotation: Path,
    output_dir: Path,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    summary_path = output_dir / "evaluation_summary.json"
    if not args.force:
        cached = valid_cached_summary(
            summary_path, checkpoint=checkpoint, annotation=annotation
        )
        if cached is not None:
            return cached, {"return_code": 0, "resumed": True, "log": str(output_dir / "evaluation.log")}

    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / "evaluation.log"
    command = [
        sys.executable,
        str(args.repo / "scripts" / "evaluate_yolact_dataset.py"),
        "--repo", str(args.repo),
        "--checkpoint", str(checkpoint),
        "--image-root", str(image_root),
        "--annotation", str(annotation),
        "--output-root", str(output_dir),
        "--device", args.device,
        "--threshold", str(args.threshold),
        "--maximum-detections", str(args.maximum_detections),
        "--batch-size", str(args.batch_size),
        "--montage-count", str(args.montage_count),
    ]
    with log_path.open("w", encoding="utf-8") as handle:
        completed = subprocess.run(
            command,
            cwd=args.repo,
            stdout=handle,
            stderr=subprocess.STDOUT,
            check=False,
        )
    run_info = {
        "return_code": completed.returncode,
        "resumed": False,
        "log": str(log_path),
        "command": command,
    }
    if completed.returncode != 0:
        return None, run_info
    summary = valid_cached_summary(
        summary_path, checkpoint=checkpoint, annotation=annotation
    )
    if summary is None:
        raise RuntimeError(f"评价返回0但摘要或可视化无效: {summary_path}")
    return summary, run_info


def write_csv(report: dict[str, Any], output: Path) -> None:
    fieldnames = [
        "iteration", "checkpoint", "evaluation_success", "return_code",
        "AP_50_95", "AP_50", "AP_75", "mask_iou_mean",
        "mask_iou_median", "mask_recall_iou_50", "mask_recall_iou_75",
    ]
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for record in report["candidates"]:
            row = {name: record.get(name) for name in fieldnames}
            row.update(record.get("metrics") or {})
            row["return_code"] = record.get("run", {}).get("return_code")
            writer.writerow(row)


def write_chart(report: dict[str, Any], output: Path) -> None:
    successful = [item for item in report["candidates"] if item["evaluation_success"]]
    figure, axes = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)
    for axis, key in zip(axes.flat, GATE_KEYS):
        iterations = [item["iteration"] for item in successful]
        values = [item["metrics"][key] for item in successful]
        if iterations:
            axis.plot(iterations, values, marker="o", linewidth=2, label="candidate valid")
        reference = report["author_valid_metrics"][key]
        axis.axhline(reference, color="tab:red", linestyle="--", label="author valid")
        if report["selected_iteration"] is not None:
            axis.axvline(report["selected_iteration"], color="tab:green", alpha=0.45)
        axis.set_title(key)
        axis.set_xlabel("training iteration")
        axis.set_ylabel("metric")
        axis.grid(alpha=0.25)
        axis.legend()
    figure.suptitle(
        "YOLACT valid-only checkpoint selection | "
        f"quality_passed={report['quality_passed']} | test_used_for_selection=False"
    )
    figure.savefig(output, dpi=160)
    plt.close(figure)
    validate_visual(output)


def main() -> int:
    args = parse_args()
    args.repo = args.repo.resolve()
    args.checkpoint_dir = args.checkpoint_dir.resolve()
    args.author_checkpoint = args.author_checkpoint.resolve()
    args.valid_image_root = args.valid_image_root.resolve()
    args.valid_annotation = args.valid_annotation.resolve()
    args.output_root = args.output_root.resolve()
    required_paths = [
        args.repo / "scripts" / "evaluate_yolact_dataset.py",
        args.checkpoint_dir,
        args.author_checkpoint,
        args.valid_image_root,
        args.valid_annotation,
    ]
    if any(not path.exists() for path in required_paths):
        missing = [str(path) for path in required_paths if not path.exists()]
        raise RuntimeError(f"YOLACT选优输入缺失: {missing}")
    checkpoints = sorted(
        args.checkpoint_dir.glob(args.checkpoint_pattern), key=checkpoint_iteration
    )
    if not checkpoints:
        raise RuntimeError("没有找到正式迭代checkpoint，拒绝对last文件含糊选模")
    if any(path.stat().st_size < 1_000_000 for path in checkpoints):
        raise RuntimeError("存在过小或空YOLACT checkpoint")

    author_summary, author_run = run_evaluation(
        args=args,
        checkpoint=args.author_checkpoint,
        image_root=args.valid_image_root,
        annotation=args.valid_annotation,
        output_dir=args.output_root / "valid" / "author_reference",
    )
    if author_summary is None:
        raise RuntimeError(f"作者valid控制评价失败: {author_run}")

    records = []
    for checkpoint in checkpoints:
        iteration = checkpoint_iteration(checkpoint)
        summary, run = run_evaluation(
            args=args,
            checkpoint=checkpoint,
            image_root=args.valid_image_root,
            annotation=args.valid_annotation,
            output_dir=args.output_root / "valid" / f"iteration_{iteration:06d}",
        )
        records.append(
            {
                "iteration": iteration,
                "checkpoint": str(checkpoint),
                "evaluation_success": summary is not None,
                "metrics": extract_yolact_metrics(summary) if summary is not None else None,
                "run": run,
            }
        )

    report = build_valid_selection_report(
        candidate_records=records,
        author_summary=author_summary,
        required_fraction=args.required_fraction,
    )
    report["author_checkpoint"] = str(args.author_checkpoint)
    report["author_valid_run"] = author_run
    report["test_evaluation_requested"] = bool(args.run_test)
    report["test_evaluation_performed"] = False
    report["test_comparison"] = None

    # test只能在valid门禁已经通过之后运行；没有达标时明确拒绝，而不是偷看test选模型。
    if args.run_test:
        if args.test_image_root is None or args.test_annotation is None:
            raise RuntimeError("--run-test需要--test-image-root和--test-annotation")
        if not report["quality_passed"]:
            report["test_refusal_reason"] = "valid quality gate did not pass"
        else:
            test_image_root = args.test_image_root.resolve()
            test_annotation = args.test_annotation.resolve()
            if not test_image_root.is_dir() or not test_annotation.is_file():
                raise RuntimeError("YOLACT test输入不存在")
            selected = Path(report["selected_checkpoint"])
            candidate_test, candidate_run = run_evaluation(
                args=args,
                checkpoint=selected,
                image_root=test_image_root,
                annotation=test_annotation,
                output_dir=args.output_root / "test" / "selected_candidate",
            )
            author_test, author_test_run = run_evaluation(
                args=args,
                checkpoint=args.author_checkpoint,
                image_root=test_image_root,
                annotation=test_annotation,
                output_dir=args.output_root / "test" / "author_reference",
            )
            if candidate_test is None or author_test is None:
                raise RuntimeError("valid通过后test评价执行失败")
            report["test_evaluation_performed"] = True
            report["test_comparison"] = {
                "selected_checkpoint": str(selected),
                "candidate": extract_yolact_metrics(candidate_test),
                "author": extract_yolact_metrics(author_test),
                "candidate_run": candidate_run,
                "author_run": author_test_run,
            }

    args.output_root.mkdir(parents=True, exist_ok=True)
    write_csv(report, args.output_root / "valid_metrics.csv")
    write_chart(report, args.output_root / "valid_selection.png")
    if report["selected_checkpoint"]:
        selected_link = args.output_root / "selected_checkpoint.pth"
        if selected_link.exists() or selected_link.is_symlink():
            selected_link.unlink()
        selected_link.symlink_to(Path(report["selected_checkpoint"]))
        report["selected_checkpoint_link"] = str(selected_link)
        montage = (
            args.output_root
            / "valid"
            / f"iteration_{int(report['selected_iteration']):06d}"
            / "yolact_validation_gt_prediction_montage.jpg"
        )
        if montage.is_file():
            shutil.copy2(montage, args.output_root / "selected_valid_montage.jpg")
    report["output_files"] = [
        "selection_report.json", "valid_metrics.csv", "valid_selection.png",
    ] + (["selected_valid_montage.jpg", "selected_checkpoint.pth"] if report["selected_checkpoint"] else [])
    atomic_json(args.output_root / "selection_report.json", report)
    print(json.dumps(report, ensure_ascii=False))
    return 0 if report["quality_passed"] and (not args.run_test or report["test_evaluation_performed"]) else 2


if __name__ == "__main__":
    raise SystemExit(main())

