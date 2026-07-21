#!/usr/bin/env python3
"""并行运行四路官方 DeepLabCut TensorFlow 推理并记录资源。

该脚本只负责调度已经验证过的 ``run_official_dlc_video.py``，不修改模型图。
每个相机拥有独立日志和输出目录，主进程在所有子进程结束后写入严格的汇总
JSON；任意一路失败都会以非零状态退出，避免把部分结果误报为全量成功。
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--checkpoint-prefix", required=True)
    parser.add_argument("--video-pattern", required=True, help="必须含 {camera}")
    parser.add_argument("--segmentation-pattern", required=True, help="必须含 {camera}")
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--camera-count", type=int, default=4)
    parser.add_argument("--frame-count", type=int, default=900)
    parser.add_argument("--gpu", default="0", help="CUDA_VISIBLE_DEVICES 值")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--max-workers", type=int, default=0, help="0 表示 camera-count")
    parser.add_argument("--sample-seconds", type=float, default=5.0)
    return parser.parse_args()


def _sample_gpu(path: Path, stop: threading.Event, interval: float) -> None:
    """后台采样 GPU，采样失败写入错误行但不掩盖主任务失败。"""

    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "timestamp_unix",
        "gpu_index",
        "name",
        "memory_used_mib",
        "memory_total_mib",
        "utilization_percent",
        "temperature_c",
        "power_w",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        while not stop.is_set():
            completed = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=index,name,memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                capture_output=True,
                check=False,
            )
            now = time.time()
            rows = []
            if completed.returncode == 0:
                for line in completed.stdout.splitlines():
                    values = [item.strip() for item in line.split(",")]
                    if len(values) == 7:
                        rows.append(dict(zip(fields, [now, *values])))
            if not rows:
                rows = [dict(zip(fields, [now, "", "", "", "", "", "", ""]))]
            writer.writerows(rows)
            handle.flush()
            stop.wait(interval)


def _run_camera(args: argparse.Namespace, camera: int) -> dict[str, Any]:
    video = Path(args.video_pattern.format(camera=camera))
    segmentation = Path(args.segmentation_pattern.format(camera=camera))
    camera_root = args.output_root / f"camera-{camera}"
    camera_root.mkdir(parents=True, exist_ok=True)
    log_path = camera_root / "dlc_inference.log"
    command = [
        sys.executable,
        str(args.repo / "scripts" / "run_official_dlc_video.py"),
        "--checkpoint-prefix",
        args.checkpoint_prefix,
        "--video",
        str(video),
        "--segmentation-json",
        str(segmentation),
        "--output-dir",
        str(camera_root),
        "--max-frames",
        str(args.frame_count),
        "--start-frame",
        "0",
        "--batch-size",
        str(args.batch_size),
    ]
    environment = os.environ.copy()
    environment["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    environment.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")
    # 运行目录固定在 /home/wk_workspace/code/SBeA；优先使用实际 Python
    # 前缀，避免路径迁移后把 CUDA 动态库写死到工程目录。
    conda_prefix = Path(sys.prefix)
    library_dirs = [
        str(conda_prefix / "lib"),
        str(conda_prefix / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages" / "torch" / "lib"),
    ]
    existing = environment.get("LD_LIBRARY_PATH")
    environment["LD_LIBRARY_PATH"] = os.pathsep.join(
        [path for path in library_dirs if Path(path).is_dir()]
        + ([existing] if existing else [])
    )
    started = time.time()
    with log_path.open("w", encoding="utf-8", buffering=1) as handle:
        handle.write(json.dumps({"event": "start", "camera": camera, "command": command}, ensure_ascii=False) + "\n")
        completed = subprocess.run(
            command,
            cwd=args.repo,
            env=environment,
            stdout=handle,
            stderr=subprocess.STDOUT,
            check=False,
        )
        elapsed = time.time() - started
        handle.write(json.dumps({"event": "finish", "camera": camera, "return_code": completed.returncode, "elapsed_seconds": elapsed}, ensure_ascii=False) + "\n")
    return {
        "camera": camera,
        "video": str(video),
        "segmentation_json": str(segmentation),
        "output_dir": str(camera_root),
        "log": str(log_path),
        "return_code": int(completed.returncode),
        "elapsed_seconds": elapsed,
    }


def main() -> int:
    args = parse_args()
    if args.camera_count < 1 or args.frame_count < 1:
        raise ValueError("camera-count 和 frame-count 必须为正数")
    if args.batch_size != 1:
        raise ValueError("发布版 DLC 图固定 batch=1；不能通过调大 batch 改变模型语义")
    args.repo = args.repo.resolve()
    args.output_root = args.output_root.resolve()
    args.output_root.mkdir(parents=True, exist_ok=True)
    for camera in range(args.camera_count):
        video = Path(args.video_pattern.format(camera=camera))
        segmentation = Path(args.segmentation_pattern.format(camera=camera))
        if not video.is_file() or not segmentation.is_file():
            raise FileNotFoundError(f"camera-{camera} 输入缺失: video={video} segmentation={segmentation}")

    resource_stop = threading.Event()
    resource_thread = threading.Thread(
        target=_sample_gpu,
        args=(args.output_root / "resource_samples.csv", resource_stop, args.sample_seconds),
        daemon=True,
    )
    resource_thread.start()
    started = time.time()
    results: list[dict[str, Any]] = []
    # 每个相机是独立 TensorFlow 进程，允许 GPU memory growth；四路并行可避免
    # 发布图的单路固定 batch=1 成为总吞吐瓶颈。
    workers = args.max_workers if args.max_workers > 0 else args.camera_count
    from concurrent.futures import ThreadPoolExecutor, as_completed

    with ThreadPoolExecutor(max_workers=min(workers, args.camera_count)) as executor:
        futures = [executor.submit(_run_camera, args, camera) for camera in range(args.camera_count)]
        for future in as_completed(futures):
            results.append(future.result())
    resource_stop.set()
    resource_thread.join(timeout=max(2.0, args.sample_seconds * 2))
    results.sort(key=lambda item: item["camera"])
    payload = {
        "success": all(item["return_code"] == 0 for item in results),
        "camera_count": args.camera_count,
        "frame_count": args.frame_count,
        "checkpoint_prefix": args.checkpoint_prefix,
        "gpu": args.gpu,
        "elapsed_seconds": time.time() - started,
        "cameras": results,
        "resource_samples": str(args.output_root / "resource_samples.csv"),
    }
    summary_path = args.output_root / "dlc_multiview_summary.json"
    summary_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False))
    return 0 if payload["success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
