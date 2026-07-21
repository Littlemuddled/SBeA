#!/usr/bin/env python3
"""运行rec11作者/当前VisTR×作者/当前DLC四组受控3D消融。"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt

from sbea_linux.evaluation.reconstruction_ablation import (
    COMBINATIONS,
    build_reconstruction_ablation_report,
    validate_reconstruction_run,
)
from sbea_linux.visualization.common import (
    assert_visual_files,
    atomic_json,
    bgr_color,
    finish_video_writer,
    open_video_writer,
    save_figure,
)


KEYPOINT_NAMES = [
    "nose", "left_ear", "right_ear", "neck", "left_front_limb",
    "right_front_limb", "left_hind_limb", "right_hind_limb",
    "left_front_claw", "right_front_claw", "left_hind_claw",
    "right_hind_claw", "back", "root_tail", "mid_tail", "tip_tail",
]
EDGES = [
    (0, 1), (0, 2), (1, 3), (2, 3), (3, 12), (12, 13), (13, 14),
    (14, 15), (3, 4), (3, 5), (4, 8), (5, 9), (12, 6), (12, 7),
    (6, 10), (7, 11),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--author-segmentation-root", type=Path, required=True)
    parser.add_argument("--current-segmentation-root", type=Path, required=True)
    parser.add_argument("--author-pose-root", type=Path, required=True)
    parser.add_argument("--current-pose-root", type=Path, required=True)
    parser.add_argument("--author-dlc-checkpoint", type=Path, required=True)
    parser.add_argument("--current-dlc-checkpoint", type=Path, required=True)
    parser.add_argument("--video-pattern", required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--corrected-identity-csv", type=Path, required=True)
    parser.add_argument("--reference-id3d", type=Path)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--frame-count", type=int, default=900)
    parser.add_argument("--score-threshold", type=float, default=0.5)
    parser.add_argument("--max-mean-reprojection", type=float, default=100.0)
    parser.add_argument("--pose-video-frames", type=int, default=900)
    parser.add_argument("--force-cross-pose", action="store_true")
    parser.add_argument("--force-reconstruction", action="store_true")
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="只核对四路原始输入和两组已有姿态，不启动TensorFlow或重建",
    )
    return parser.parse_args()


def segmentation_json(root: Path, video: Path, camera: int) -> Path:
    # 官方最小包是平铺JSON，Python流水线输出按camera目录组织；两者都只读支持。
    name = f"{video.stem}-correctedresult.json"
    nested = root / f"camera-{camera}" / name
    flat = root / name
    return nested if nested.is_file() or not flat.is_file() else flat


@lru_cache(maxsize=None)
def content_sha256(path_text: str) -> str:
    """对消融输入做完整内容指纹，允许同一公开文件存在于不同解压目录。"""

    digest = hashlib.sha256()
    with Path(path_text).open("rb") as handle:
        while True:
            chunk = handle.read(4 * 1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def require_same_content(recorded: Path, requested: Path, context: str) -> None:
    if not recorded.is_file() or not requested.is_file():
        raise RuntimeError(f"{context}文件缺失: recorded={recorded} requested={requested}")
    if recorded.stat().st_size != requested.stat().st_size or content_sha256(
        str(recorded.resolve())
    ) != content_sha256(str(requested.resolve())):
        raise RuntimeError(
            f"{context}路径不同且内容指纹不一致: recorded={recorded} requested={requested}"
        )


def validate_pose_camera(
    *,
    root: Path,
    camera: int,
    video: Path,
    segmentation: Path,
    checkpoint_prefix: Path,
    frame_count: int,
) -> dict[str, Any]:
    camera_root = root / f"camera-{camera}"
    summary_path = camera_root / "dlc_video_summary.json"
    npz_path = camera_root / "dlc_video_poses.npz"
    if not summary_path.is_file() or not npz_path.is_file():
        raise RuntimeError(f"姿态输出缺失: {camera_root}")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    expected = {
        "checkpoint_prefix": str(checkpoint_prefix),
        "frame_count": frame_count,
        "instance_count": 2,
        "keypoint_count": 16,
        "nan_count": 0,
    }
    mismatches = {
        key: (summary.get(key), value)
        for key, value in expected.items()
        if summary.get(key) != value
    }
    if mismatches:
        raise RuntimeError(f"姿态摘要与消融输入不一致: {mismatches}")
    # 作者最小包和全量包含有内容相同、路径不同的rec11文件；必须比完整SHA256，不能只
    # 比basename或文件大小后放行。
    require_same_content(Path(summary["video"]), video, "姿态源视频")
    require_same_content(
        Path(summary["segmentation_json"]), segmentation, "姿态源分割JSON"
    )
    with np.load(npz_path) as payload:
        points = np.asarray(payload["keypoints"], dtype=float)
    if points.shape != (frame_count, 2, 16, 3) or not np.isfinite(points).all():
        raise RuntimeError(f"姿态数组无效: {npz_path} shape={points.shape}")
    return summary


def tensorflow_environment(device: str) -> dict[str, str]:
    environment = os.environ.copy()
    library_dirs = [
        Path(sys.prefix) / "lib",
        Path(sys.prefix)
        / "lib"
        / f"python{sys.version_info.major}.{sys.version_info.minor}"
        / "site-packages"
        / "torch"
        / "lib",
    ]
    existing = environment.get("LD_LIBRARY_PATH")
    environment["LD_LIBRARY_PATH"] = os.pathsep.join(
        [str(path) for path in library_dirs if path.is_dir()]
        + ([existing] if existing else [])
    )
    if device.startswith("cuda:"):
        environment["CUDA_VISIBLE_DEVICES"] = device.split(":", 1)[1]
    return environment


def run_cross_pose(
    *,
    args: argparse.Namespace,
    name: str,
    segmentation_root: Path,
    checkpoint_prefix: Path,
    output_root: Path,
) -> Path:
    pose_root = output_root / "cross_pose" / name
    environment = tensorflow_environment(args.device)
    for camera in range(4):
        video = Path(args.video_pattern.format(camera=camera))
        segmentation = segmentation_json(segmentation_root, video, camera)
        camera_root = pose_root / f"camera-{camera}"
        valid = False
        if not args.force_cross_pose:
            try:
                validate_pose_camera(
                    root=pose_root, camera=camera, video=video,
                    segmentation=segmentation, checkpoint_prefix=checkpoint_prefix,
                    frame_count=args.frame_count,
                )
                valid = True
            except (OSError, ValueError, RuntimeError, json.JSONDecodeError):
                valid = False
        if valid:
            continue
        camera_root.mkdir(parents=True, exist_ok=True)
        log = camera_root / "dlc_inference.log"
        command = [
            sys.executable, str(args.repo / "scripts" / "run_official_dlc_video.py"),
            "--checkpoint-prefix", str(checkpoint_prefix),
            "--video", str(video),
            "--segmentation-json", str(segmentation),
            "--output-dir", str(camera_root),
            "--max-frames", str(args.frame_count),
            "--start-frame", "0",
            "--batch-size", "1",
            "--keypoint-names", ",".join(KEYPOINT_NAMES),
        ]
        with log.open("w", encoding="utf-8") as handle:
            completed = subprocess.run(
                command, cwd=args.repo, env=environment,
                stdout=handle, stderr=subprocess.STDOUT, check=False,
            )
        (camera_root / "dlc_inference.status").write_text(
            f"{completed.returncode}\n", encoding="utf-8"
        )
        if completed.returncode != 0:
            raise RuntimeError(f"交叉DLC推理失败: {name} camera-{camera} log={log}")
        validate_pose_camera(
            root=pose_root, camera=camera, video=video,
            segmentation=segmentation, checkpoint_prefix=checkpoint_prefix,
            frame_count=args.frame_count,
        )
    return pose_root


def validate_existing_pose_root(
    *, args: argparse.Namespace, root: Path, segmentation_root: Path,
    checkpoint_prefix: Path,
) -> None:
    for camera in range(4):
        video = Path(args.video_pattern.format(camera=camera))
        validate_pose_camera(
            root=root, camera=camera, video=video,
            segmentation=segmentation_json(segmentation_root, video, camera),
            checkpoint_prefix=checkpoint_prefix, frame_count=args.frame_count,
        )


def write_pose_video(
    *, args: argparse.Namespace, name: str, pose_root: Path, target: Path
) -> Path:
    if target.is_file() and target.stat().st_size > 0:
        capture = cv2.VideoCapture(str(target))
        valid = capture.isOpened() and int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) > 0
        capture.release()
        if valid:
            return target
    pose = []
    captures = []
    for camera in range(4):
        with np.load(pose_root / f"camera-{camera}" / "dlc_video_poses.npz") as payload:
            pose.append(np.asarray(payload["keypoints"], dtype=float))
        capture = cv2.VideoCapture(args.video_pattern.format(camera=camera))
        if not capture.isOpened():
            raise RuntimeError(f"无法打开消融可视化视频camera-{camera}")
        captures.append(capture)
    count = min(args.pose_video_frames, *(points.shape[0] for points in pose))
    writer, temporary = open_video_writer(target, 30.0, (960, 720))
    for frame_index in range(count):
        panels = []
        for camera, capture in enumerate(captures):
            ok, frame = capture.read()
            if not ok:
                raise RuntimeError(f"姿态消融可视化读取失败camera-{camera} frame={frame_index}")
            for animal in range(2):
                xy = pose[camera][frame_index, animal, :, :2]
                score = pose[camera][frame_index, animal, :, 2]
                visible = np.isfinite(xy).all(axis=1) & (score >= args.score_threshold)
                for first, second in EDGES:
                    if visible[first] and visible[second]:
                        cv2.line(frame, tuple(np.rint(xy[first]).astype(int)),
                                 tuple(np.rint(xy[second]).astype(int)),
                                 bgr_color(animal), 2, cv2.LINE_AA)
                for keypoint in np.flatnonzero(visible):
                    cv2.circle(frame, tuple(np.rint(xy[keypoint]).astype(int)),
                               3, bgr_color(animal), -1)
            cv2.putText(frame, f"{name} | cam {camera} | frame {frame_index}",
                        (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.58,
                        (255, 255, 255), 2, cv2.LINE_AA)
            panels.append(cv2.resize(frame, (480, 360), interpolation=cv2.INTER_AREA))
        writer.write(np.concatenate([
            np.concatenate(panels[:2], axis=1),
            np.concatenate(panels[2:], axis=1),
        ], axis=0))
    for capture in captures:
        capture.release()
    finish_video_writer(writer, temporary, target)
    return target


def run_reconstruction(
    *, args: argparse.Namespace, name: str, pose_root: Path, output_dir: Path
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / f"{name}-reconstruction-summary.json"
    status_path = output_dir / "reconstruction.status"
    return_code: int | None = None
    if not args.force_reconstruction and summary_path.is_file() and status_path.is_file():
        try:
            return_code = int(status_path.read_text(encoding="utf-8").strip())
            return validate_reconstruction_run(
                name=name, output_dir=output_dir, return_code=return_code
            )
        except (OSError, ValueError, RuntimeError, json.JSONDecodeError):
            return_code = None
    command = [
        sys.executable, str(args.repo / "scripts" / "reconstruct_official_30s.py"),
        "--pose-root", str(pose_root),
        "--calibration", str(args.calibration),
        "--calibration-format", "matlab_sbea",
        "--corrected-identity-csv", str(args.corrected_identity_csv),
        "--output-dir", str(output_dir),
        "--output-stem", name,
        "--score-threshold", str(args.score_threshold),
        "--max-mean-reprojection", str(args.max_mean_reprojection),
        "--diagnostic-output-on-quality-failure",
        "--triangulation-mode", "robust_subset",
        "--robust-reprojection-threshold-px", "45",
        "--robust-min-views", "2",
        "--cross-view-matching-mode", "auto",
        "--cross-view-matching-beam-width", "64",
        "--cross-view-matching-min-cameras-before-prune", "3",
        "--cross-view-matching-max-exhaustive-candidates", "4096",
        "--camera-names", "camera-0,camera-1,camera-2,camera-3",
        "--ground-keypoint-indices", "8,9,10,11",
        "--identity-csv-track-order", "1,0",
        "--camera-matrix-order", "3,0,1,2",
        "--identity-source-note", "Controlled four-way ablation using one fixed provided identity CSV",
    ]
    if args.reference_id3d is not None:
        command += ["--official-id3d", str(args.reference_id3d)]
    with (output_dir / "reconstruction.log").open("w", encoding="utf-8") as handle:
        completed = subprocess.run(
            command, cwd=args.repo, stdout=handle,
            stderr=subprocess.STDOUT, check=False,
        )
    status_path.write_text(f"{completed.returncode}\n", encoding="utf-8")
    return validate_reconstruction_run(
        name=name, output_dir=output_dir, return_code=completed.returncode
    )


def run_inspection(
    *, args: argparse.Namespace, name: str, pose_root: Path, output_dir: Path
) -> list[Path]:
    diagnostic = output_dir / "diagnostics"
    command = [
        sys.executable, str(args.repo / "scripts" / "inspect_reconstruction.py"),
        "--reconstruction-npz", str(output_dir / f"{name}-reconstruction.npz"),
        "--pose-root", str(pose_root),
        "--calibration", str(args.calibration),
        "--video-pattern", args.video_pattern,
        "--output-dir", str(diagnostic),
        "--top-k", "6",
        "--camera-matrix-order", "3,0,1,2",
    ]
    if args.reference_id3d is not None:
        command += ["--official-id3d", str(args.reference_id3d)]
    diagnostic.mkdir(parents=True, exist_ok=True)
    with (diagnostic / "inspection.log").open("w", encoding="utf-8") as handle:
        completed = subprocess.run(
            command, cwd=args.repo, stdout=handle,
            stderr=subprocess.STDOUT, check=False,
        )
    (diagnostic / "inspection.status").write_text(
        f"{completed.returncode}\n", encoding="utf-8"
    )
    if completed.returncode != 0:
        raise RuntimeError(f"重建可视诊断失败: {name}")
    images = sorted(diagnostic.glob("worst_frame_*_reprojection.png"))
    summary = diagnostic / "reconstruction_diagnostics.json"
    if len(images) != 6 or not summary.is_file():
        raise RuntimeError(f"重建诊断产物不完整: {name}")
    assert_visual_files(images)
    return images


def write_report_outputs(report: dict[str, Any], output_root: Path) -> list[Path]:
    csv_path = output_root / "four_way_reconstruction_metrics.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        fieldnames = [
            "name", "return_code", "quality_passed",
            "mean_reprojection_error_pixels", "median_reprojection_error_pixels",
            "p95_reprojection_error_pixels", "max_reprojection_error_pixels",
            "mean_selected_view_count",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for record in report["records"]:
            row = {key: record.get(key) for key in fieldnames}
            row.update(record["metrics"])
            writer.writerow(row)
    names = [record["name"] for record in report["records"]]
    means = [record["metrics"]["mean_reprojection_error_pixels"] for record in report["records"]]
    p95 = [record["metrics"]["p95_reprojection_error_pixels"] for record in report["records"]]
    figure, axes = plt.subplots(1, 2, figsize=(15, 6), constrained_layout=True)
    colors = ["#3b82f6" if record["quality_passed"] else "#ef4444" for record in report["records"]]
    for axis_index, (axis, values, title) in enumerate(zip(
        axes, (means, p95), ("Mean reprojection error", "P95 reprojection error")
    )):
        axis.bar(range(4), values, color=colors)
        if axis_index == 0:
            axis.axhline(100.0, color="black", linestyle="--", label="100 px mean gate")
        axis.set_xticks(range(4), [name.replace("__", "\n") for name in names], rotation=10)
        axis.set_ylabel("pixels")
        axis.set_title(title)
        axis.grid(axis="y", alpha=0.25)
        for index, value in enumerate(values):
            axis.text(index, value, f"{value:.2f}", ha="center", va="bottom")
    figure.suptitle(
        "Controlled 2x2 reconstruction ablation | "
        f"dominant average source: {report['dominant_average_error_source']}"
    )
    chart = output_root / "four_way_reconstruction_ablation.png"
    save_figure(figure, chart)
    atomic_json(output_root / "four_way_reconstruction_report.json", report)
    assert_visual_files([chart])
    return [chart]


def main() -> int:
    args = parse_args()
    args.repo = args.repo.resolve()
    args.author_segmentation_root = args.author_segmentation_root.resolve()
    args.current_segmentation_root = args.current_segmentation_root.resolve()
    args.author_pose_root = args.author_pose_root.resolve()
    args.current_pose_root = args.current_pose_root.resolve()
    args.author_dlc_checkpoint = args.author_dlc_checkpoint.resolve()
    args.current_dlc_checkpoint = args.current_dlc_checkpoint.resolve()
    args.calibration = args.calibration.resolve()
    args.corrected_identity_csv = args.corrected_identity_csv.resolve()
    args.output_root = args.output_root.resolve()
    if args.reference_id3d is not None:
        args.reference_id3d = args.reference_id3d.resolve()
    if args.frame_count != 900:
        raise RuntimeError("论文消融固定900帧；短帧只能另建回归任务")
    required = [
        args.repo / "scripts" / "run_official_dlc_video.py",
        args.repo / "scripts" / "reconstruct_official_30s.py",
        args.repo / "scripts" / "inspect_reconstruction.py",
        args.author_segmentation_root, args.current_segmentation_root,
        args.author_pose_root, args.current_pose_root,
        Path(str(args.author_dlc_checkpoint) + ".meta"),
        Path(str(args.current_dlc_checkpoint) + ".meta"),
        args.calibration, args.corrected_identity_csv,
    ] + [Path(args.video_pattern.format(camera=camera)) for camera in range(4)]
    if args.reference_id3d is not None:
        required.append(args.reference_id3d)
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise RuntimeError(f"四组消融输入缺失: {missing}")
    args.output_root.mkdir(parents=True, exist_ok=True)

    validate_existing_pose_root(
        args=args, root=args.author_pose_root,
        segmentation_root=args.author_segmentation_root,
        checkpoint_prefix=args.author_dlc_checkpoint,
    )
    validate_existing_pose_root(
        args=args, root=args.current_pose_root,
        segmentation_root=args.current_segmentation_root,
        checkpoint_prefix=args.current_dlc_checkpoint,
    )
    preflight = {
        "success": True,
        "validate_only": bool(args.validate_only),
        "frame_count": args.frame_count,
        "author_pose_root": str(args.author_pose_root),
        "current_pose_root": str(args.current_pose_root),
        "author_dlc_checkpoint": str(args.author_dlc_checkpoint),
        "current_dlc_checkpoint": str(args.current_dlc_checkpoint),
        "video_sha256": {
            f"camera-{camera}": content_sha256(
                str(Path(args.video_pattern.format(camera=camera)).resolve())
            )
            for camera in range(4)
        },
        "author_segmentation_sha256": {
            f"camera-{camera}": content_sha256(
                str(
                    segmentation_json(
                        args.author_segmentation_root,
                        Path(args.video_pattern.format(camera=camera)),
                        camera,
                    ).resolve()
                )
            )
            for camera in range(4)
        },
        "current_segmentation_sha256": {
            f"camera-{camera}": content_sha256(
                str(
                    segmentation_json(
                        args.current_segmentation_root,
                        Path(args.video_pattern.format(camera=camera)),
                        camera,
                    ).resolve()
                )
            )
            for camera in range(4)
        },
    }
    atomic_json(args.output_root / "ablation_preflight.json", preflight)
    if args.validate_only:
        print(json.dumps(preflight, ensure_ascii=False))
        return 0
    pose_roots = {
        "author_vistr__author_dlc": args.author_pose_root,
        "author_vistr__current_dlc": run_cross_pose(
            args=args, name="author_vistr__current_dlc",
            segmentation_root=args.author_segmentation_root,
            checkpoint_prefix=args.current_dlc_checkpoint,
            output_root=args.output_root,
        ),
        "current_vistr__author_dlc": run_cross_pose(
            args=args, name="current_vistr__author_dlc",
            segmentation_root=args.current_segmentation_root,
            checkpoint_prefix=args.author_dlc_checkpoint,
            output_root=args.output_root,
        ),
        "current_vistr__current_dlc": args.current_pose_root,
    }

    visual_paths = []
    for name in COMBINATIONS:
        visual_paths.append(
            write_pose_video(
                args=args, name=name, pose_root=pose_roots[name],
                target=args.output_root / "pose_visualizations" / f"{name}.mp4",
            )
        )
    assert_visual_files(visual_paths)

    records = []
    for name in COMBINATIONS:
        reconstruction_root = args.output_root / "reconstruction" / name
        record = run_reconstruction(
            args=args, name=name, pose_root=pose_roots[name], output_dir=reconstruction_root
        )
        record["pose_root"] = str(pose_roots[name])
        record["pose_visualization"] = str(
            args.output_root / "pose_visualizations" / f"{name}.mp4"
        )
        record["diagnostic_images"] = [
            str(path)
            for path in run_inspection(
                args=args, name=name, pose_root=pose_roots[name],
                output_dir=reconstruction_root,
            )
        ]
        records.append(record)
    report = build_reconstruction_ablation_report(records)
    report["fixed_inputs"] = {
        "video_pattern": args.video_pattern,
        "calibration": str(args.calibration),
        "corrected_identity_csv": str(args.corrected_identity_csv),
        "reference_id3d": str(args.reference_id3d) if args.reference_id3d else None,
        "frame_count": args.frame_count,
        "score_threshold": args.score_threshold,
        "max_mean_reprojection": args.max_mean_reprojection,
    }
    report["human_viewable_outputs"] = [str(path) for path in visual_paths]
    write_report_outputs(report, args.output_root)
    print(json.dumps(report, ensure_ascii=False))
    return 0 if report["quality_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
