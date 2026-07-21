#!/usr/bin/env python3
"""在资源采样器监督下复跑/续跑统一 Python 流水线并生成资源摘要。"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
import uuid
from pathlib import Path

from sbea_linux.monitoring import summarize_resources


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--interval-seconds", type=float, default=1.0)
    parser.add_argument("--upstream-resource", action="append", default=[])
    return parser.parse_args()


def fingerprint(path: Path) -> dict[str, object]:
    if not path.is_file() or path.stat().st_size == 0:
        return {"path": str(path), "exists": False}
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(4 * 1024 * 1024):
            digest.update(chunk)
    return {
        "path": str(path),
        "exists": True,
        "size_bytes": path.stat().st_size,
        "sha256": digest.hexdigest(),
    }


def main() -> int:
    args = parse_args()
    args.repo = args.repo.resolve()
    args.config = args.config.resolve()
    args.output_root = args.output_root.resolve()
    monitoring = args.output_root / "monitoring"
    monitoring.mkdir(parents=True, exist_ok=True)
    token = uuid.uuid4().hex[:10]
    samples = monitoring / f"resource_samples_{token}.csv"
    stop_file = monitoring / f"stop_{token}"
    monitor_status = monitoring / f"monitor_{token}.status"
    monitor_log = monitoring / f"monitor_{token}.log"
    monitor_command = [
        sys.executable,
        str(args.repo / "scripts" / "monitor_resources.py"),
        "--output-csv", str(samples),
        "--project-root", str(args.repo),
        "--stop-file", str(stop_file),
        "--completion-status", str(monitor_status),
        "--interval-seconds", str(args.interval_seconds),
    ]
    with monitor_log.open("w", encoding="utf-8") as monitor_handle:
        monitor = subprocess.Popen(
            monitor_command,
            cwd=args.repo,
            stdout=monitor_handle,
            stderr=subprocess.STDOUT,
        )
        # 先保留一个稳定的基线样本；流水线完成后再保留一个尾部样本，确保
        # 极快的断点续跑也有至少两行资源数据可供统计。
        time.sleep(max(args.interval_seconds * 1.2, 1.2))
        pipeline_log = monitoring / f"pipeline_resume_validation_{token}.log"
        with pipeline_log.open("w", encoding="utf-8") as handle:
            pipeline = subprocess.run(
                [
                    sys.executable,
                    str(args.repo / "scripts" / "run_pipeline.py"),
                    "--config", str(args.config),
                    "--device", args.device,
                ],
                cwd=args.repo,
                stdout=handle,
                stderr=subprocess.STDOUT,
                check=False,
            )
        time.sleep(max(args.interval_seconds * 1.2, 1.2))
        stop_file.write_text("stop\n", encoding="ascii")
        monitor_return = monitor.wait(timeout=max(30.0, args.interval_seconds * 10))
    if pipeline.returncode != 0:
        raise RuntimeError(f"资源监督下流水线非零退出: {pipeline.returncode} log={pipeline_log}")
    if monitor_return != 0 or monitor_status.read_text(encoding="ascii").strip() != "0":
        raise RuntimeError(f"资源采样器失败: return={monitor_return} status={monitor_status}")
    summary = summarize_resources(input_csv=samples, output_dir=monitoring)
    summary["scope"] = (
        "final strict E2E resume validation after upstream VisTR, GPU DLC, "
        "reconstruction, ReID and behavior outputs completed"
    )
    summary["pipeline_log"] = str(pipeline_log)
    summary["pipeline_return_code"] = pipeline.returncode
    summary["upstream_resource_evidence"] = [
        fingerprint(Path(value).expanduser().resolve()) for value in args.upstream_resource
    ]
    report = monitoring / "resource_summary.json"
    report.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
