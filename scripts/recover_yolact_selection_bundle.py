#!/usr/bin/env python3
"""把不可读可视化所在的YOLACT选模目录恢复到新的、可审计的NAS目录。"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path
from typing import Any

import cv2

from select_yolact_checkpoint import write_chart, write_csv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument(
        "--training-summary",
        type=Path,
        default=None,
        help="原始YOLACT训练审计摘要；默认取source-root的父目录/training_summary.json",
    )
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(4 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def copy_verified(source: Path, destination: Path) -> dict[str, Any]:
    """原子复制并逐字节校验；已有同哈希文件复用，内容冲突则拒绝覆盖。"""

    source = source.resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    source_digest = sha256(source)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if not destination.is_file() or sha256(destination) != source_digest:
            raise RuntimeError(f"恢复目标已存在但内容不同: {destination}")
    else:
        temporary = destination.with_suffix(destination.suffix + ".tmp")
        shutil.copyfile(source, temporary)
        if sha256(temporary) != source_digest:
            raise RuntimeError(f"恢复复制哈希不一致: {source} -> {destination}")
        os.replace(temporary, destination)
    return {
        "source": str(source),
        "destination": str(destination.resolve()),
        "size_bytes": destination.stat().st_size,
        "sha256": source_digest,
    }


def copy_evaluation(
    source_dir: Path,
    output_dir: Path,
    *,
    recovered_checkpoint: Path,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, str]]]:
    summary_path = source_dir / "evaluation_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if summary.get("success") is not True:
        raise RuntimeError(f"YOLACT评价摘要未声明成功: {summary_path}")
    copies = []
    copied_outputs = []
    unavailable_outputs = []
    for relative in summary.get("output_files", []):
        source = source_dir / relative
        try:
            copies.append(copy_verified(source, output_dir / relative))
            copied_outputs.append(relative)
        except (OSError, RuntimeError) as error:
            # 派生摘要只声明真正恢复成功的文件；失败路径和异常完整写入来源记录。
            unavailable_outputs.append(
                {
                    "path": str(source.resolve()),
                    "exception_type": type(error).__name__,
                    "message": str(error),
                }
            )
    summary["checkpoint"] = str(recovered_checkpoint.resolve())
    summary["recovered_from_summary"] = str(summary_path.resolve())
    summary["output_files"] = copied_outputs
    summary["recovery_unavailable_output_files"] = unavailable_outputs
    atomic_json(output_dir / "evaluation_summary.json", summary)
    return summary, copies, unavailable_outputs


def main() -> int:
    args = parse_args()
    source_root = args.source_root.resolve()
    output_root = args.output_root.resolve()
    if output_root == source_root or output_root in source_root.parents:
        raise ValueError("恢复目录不能是源目录或其父目录")
    source_report_path = source_root / "selection_report.json"
    report = json.loads(source_report_path.read_text(encoding="utf-8"))
    required_flags = {
        "success": True,
        "quality_passed": True,
        "selection_split": "valid",
        "test_used_for_selection": False,
        "test_evaluation_performed": True,
    }
    for key, expected in required_flags.items():
        if report.get(key) != expected:
            raise RuntimeError(
                f"源YOLACT选模报告契约无效: {key}={report.get(key)!r}"
            )

    iteration = int(report["selected_iteration"])
    source_checkpoint = Path(report["selected_checkpoint"]).resolve()
    recovered_checkpoint = output_root / "models" / f"yolact_selected_{iteration:06d}.pth"
    checkpoint_copy = copy_verified(source_checkpoint, recovered_checkpoint)

    # 选优恢复包不仅要能推理，还必须携带产生候选checkpoint的真实训练审计。
    # 默认布局对应 yolact_full_100k/evaluation_checkpoint_selection；也允许调用方
    # 显式指定路径，避免把“找得到的最新摘要”误绑定到错误训练。
    training_summary_source = (
        args.training_summary.resolve()
        if args.training_summary is not None
        else (source_root.parent / "training_summary.json").resolve()
    )
    training_summary_copy = copy_verified(
        training_summary_source,
        output_root / "models" / "training_summary.json",
    )

    valid_source = source_root / "valid" / f"iteration_{iteration:06d}"
    test_source = source_root / "test" / "selected_candidate"
    valid_summary, valid_copies, valid_unavailable = copy_evaluation(
        valid_source,
        output_root / "valid" / f"iteration_{iteration:06d}",
        recovered_checkpoint=recovered_checkpoint,
    )
    test_summary, test_copies, test_unavailable = copy_evaluation(
        test_source,
        output_root / "test" / "selected_candidate",
        recovered_checkpoint=recovered_checkpoint,
    )

    report["selected_checkpoint"] = str(recovered_checkpoint.resolve())
    report["selected_checkpoint_link"] = str(
        (output_root / "selected_checkpoint.pth").resolve()
    )
    for candidate in report.get("candidates", []):
        if int(candidate.get("iteration", -1)) == iteration:
            candidate["checkpoint"] = str(recovered_checkpoint.resolve())
    report["recovery_provenance"] = {
        "source_selection_report": str(source_report_path),
        "source_selection_report_sha256": sha256(source_report_path),
        "checkpoint_copy": checkpoint_copy,
        "training_summary_copy": training_summary_copy,
        "training_summary_source": str(training_summary_source),
        "reason": "source visual became unreadable; metrics and selected weights are unchanged",
        "valid_summary_checkpoint_rewritten_only": valid_summary["checkpoint"],
        "test_summary_checkpoint_rewritten_only": test_summary["checkpoint"],
        "valid_copies": valid_copies,
        "test_copies": test_copies,
        "valid_unavailable_output_files": valid_unavailable,
        "test_unavailable_output_files": test_unavailable,
    }

    output_root.mkdir(parents=True, exist_ok=True)
    write_csv(report, output_root / "valid_metrics.csv")
    write_chart(report, output_root / "valid_selection.png")
    montage = source_root / "selected_valid_montage.jpg"
    copy_verified(montage, output_root / "selected_valid_montage.jpg")
    link = output_root / "selected_checkpoint.pth"
    if link.exists() or link.is_symlink():
        if not link.is_symlink() or link.resolve() != recovered_checkpoint.resolve():
            raise RuntimeError(f"恢复checkpoint链接冲突: {link}")
    else:
        temporary_link = output_root / "selected_checkpoint.pth.tmp"
        temporary_link.symlink_to(recovered_checkpoint)
        os.replace(temporary_link, link)

    report["output_files"] = [
        "selection_report.json",
        "valid_metrics.csv",
        "valid_selection.png",
        "selected_valid_montage.jpg",
        "selected_checkpoint.pth",
    ]
    atomic_json(output_root / "selection_report.json", report)

    for image_path in (
        output_root / "valid_selection.png",
        output_root / "selected_valid_montage.jpg",
    ):
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None or image.size == 0:
            raise RuntimeError(f"恢复YOLACT可视化无法解码: {image_path}")
    result = {
        "success": True,
        "output_root": str(output_root),
        "selection_report": str(output_root / "selection_report.json"),
        "selected_iteration": iteration,
        "selected_checkpoint_sha256": checkpoint_copy["sha256"],
        "training_summary_sha256": training_summary_copy["sha256"],
        "quality_passed": report["quality_passed"],
        "test_evaluation_performed": report["test_evaluation_performed"],
    }
    atomic_json(output_root / "recovery_summary.json", result)
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
