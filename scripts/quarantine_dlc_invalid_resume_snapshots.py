#!/usr/bin/env python3
"""隔离因DLC 2.2恢复学习率重置而失效的快照，并保存可视化取证。"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

import matplotlib
import numpy as np
import yaml

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sbea_linux.training.dlc_checkpoint import checkpoint_files  # noqa: E402
from sbea_linux.training.dlc_schedule import normalize_multi_step  # noqa: E402


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(4 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _fingerprint(path: Path) -> dict[str, object]:
    return {
        "path": str(path.resolve()),
        "size_bytes": path.stat().st_size,
        "sha256": _sha256(path),
    }


def _learning_rate(schedule: list[list[float | int]], iteration: np.ndarray) -> np.ndarray:
    values = np.empty_like(iteration, dtype=np.float64)
    previous = 0
    for learning_rate, end in schedule:
        values[(iteration >= previous) & (iteration <= int(end))] = float(learning_rate)
        previous = int(end) + 1
    return values


def _schedule_figure(
    *, schedule: list[list[float | int]], resume_iteration: int, output: Path
) -> None:
    final_iteration = int(schedule[-1][1])
    iterations = np.arange(0, final_iteration + 1, 1000, dtype=np.int64)
    expected = _learning_rate(schedule, iterations)
    # 失效运行把relative iteration从0重新传给原计划，因此60万之后又从第一段开始。
    wrong = expected.copy()
    resumed = iterations >= resume_iteration
    wrong[resumed] = _learning_rate(
        schedule, iterations[resumed] - resume_iteration
    )
    figure, axis = plt.subplots(figsize=(12, 6), constrained_layout=True)
    axis.step(iterations, expected, where="post", label="Expected absolute schedule", linewidth=2)
    axis.step(
        iterations,
        wrong,
        where="post",
        label="Invalid reset schedule after resume",
        linewidth=2,
        color="tab:red",
    )
    axis.axvline(resume_iteration, color="black", linestyle="--", label="Resume checkpoint")
    axis.set(
        title="DeepLabCut 2.2 resume learning-rate reset evidence",
        xlabel="Absolute training iteration",
        ylabel="Learning rate",
        yscale="log",
    )
    axis.grid(alpha=0.25)
    axis.legend()
    figure.savefig(output, dpi=180)
    plt.close(figure)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-dir", type=Path, required=True)
    parser.add_argument("--keep-through-iteration", type=int, required=True)
    parser.add_argument("--resume-iteration", type=int, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--reason", required=True)
    args = parser.parse_args()
    train_dir = args.train_dir.resolve()
    output_dir = args.output_dir.resolve()
    if not train_dir.is_dir() or args.keep_through_iteration < 1:
        raise RuntimeError("DLC train目录或保留步数无效")
    if output_dir == train_dir or train_dir not in output_dir.parents:
        raise RuntimeError("隔离目录必须位于对应DLC train目录内部")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise RuntimeError(f"隔离目录已存在且非空，拒绝混入第二次运行: {output_dir}")

    pose_config = train_dir / "pose_cfg.yaml"
    pose_payload = yaml.safe_load(pose_config.read_text(encoding="utf-8"))
    schedule = normalize_multi_step(pose_payload.get("multi_step"))
    prefixes = sorted(
        {
            path.with_suffix("")
            for path in train_dir.glob("snapshot-*.index")
        },
        key=lambda path: int(path.name.rsplit("-", 1)[1]),
    )
    kept = [
        prefix
        for prefix in prefixes
        if int(prefix.name.rsplit("-", 1)[1]) <= args.keep_through_iteration
    ]
    invalid = [prefix for prefix in prefixes if prefix not in kept]
    if not kept or int(kept[-1].name.rsplit("-", 1)[1]) != args.keep_through_iteration:
        raise RuntimeError("指定保留终点没有完整checkpoint")
    if not invalid:
        raise RuntimeError("没有找到需要隔离的失效checkpoint")

    source_files: list[tuple[Path, Path]] = []
    for prefix in invalid:
        for source in checkpoint_files(prefix, require_meta=True):
            source_files.append((source, output_dir / source.name))
    for name in ("checkpoint", "learning_stats.csv"):
        source = train_dir / name
        if source.is_file():
            source_files.append((source, output_dir / source.name))
    if any(target.exists() for _, target in source_files):
        raise RuntimeError("隔离目标文件已存在，拒绝覆盖")

    output_dir.mkdir(parents=True, exist_ok=True)
    before = [_fingerprint(source) for source, _ in source_files]
    for source, target in source_files:
        os.replace(source, target)
    log_source = train_dir / "log.txt"
    log_copy = output_dir / "log_before_quarantine.txt"
    if log_source.is_file():
        shutil.copy2(log_source, log_copy)
    figure = output_dir / "resume_learning_rate_reset.png"
    _schedule_figure(
        schedule=schedule,
        resume_iteration=args.resume_iteration,
        output=figure,
    )

    # 隔离后再次完整读取保留checkpoint，防止只剩index或data的半套状态被拿来恢复。
    kept_files = checkpoint_files(kept[-1], require_meta=True)
    report = {
        "success": True,
        "reason": args.reason,
        "train_dir": str(train_dir),
        "resume_iteration": args.resume_iteration,
        "keep_through_iteration": args.keep_through_iteration,
        "kept_checkpoint": str(kept[-1]),
        "kept_checkpoint_files": [_fingerprint(path) for path in kept_files],
        "invalidated_checkpoints": [str(prefix) for prefix in invalid],
        "moved_files_before": before,
        "quarantine_dir": str(output_dir),
        "original_multi_step": schedule,
        "output_files": [str(figure), str(log_copy)] if log_copy.is_file() else [str(figure)],
    }
    report_path = output_dir / "quarantine_report.json"
    temporary = report_path.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    os.replace(temporary, report_path)
    print(json.dumps(report, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

