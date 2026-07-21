"""汇总长任务资源 CSV，并生成人可直接查看的时序图。"""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402


NUMERIC_FIELDS = [
    "tracked_process_count",
    "tracked_cpu_core_percent",
    "tracked_rss_gib",
    "system_cpu_percent",
    "system_load_1m",
    "system_ram_used_gib",
    "gpu_utilization_percent_global",
    "gpu_memory_used_mib_global",
    "tracked_gpu_memory_mib",
    "gpu_temperature_c",
    "gpu_power_w",
]


def _statistics(values: np.ndarray) -> dict[str, float | int]:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        raise RuntimeError("资源列没有有限数值")
    return {
        "sample_count": int(finite.size),
        "mean": float(np.mean(finite)),
        "p50": float(np.percentile(finite, 50)),
        "p95": float(np.percentile(finite, 95)),
        "maximum": float(np.max(finite)),
    }


def summarize_resources(*, input_csv: Path, output_dir: Path) -> dict[str, Any]:
    """生成 ``resource_summary.json`` 和 ``resource_timeline.png``。"""

    if not input_csv.is_file() or input_csv.stat().st_size == 0:
        raise RuntimeError(f"资源 CSV 缺失或为空: {input_csv}")
    with input_csv.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) < 2:
        raise RuntimeError(f"资源样本不足，至少需要 2 行，实际 {len(rows)}")
    epochs = np.asarray([float(row["epoch_seconds"]) for row in rows])
    elapsed_minutes = (epochs - epochs[0]) / 60.0
    values = {
        field: np.asarray([float(row[field]) for row in rows], dtype=np.float64)
        for field in NUMERIC_FIELDS
    }
    result: dict[str, Any] = {
        "success": True,
        "input_csv": str(input_csv),
        "sample_count": len(rows),
        "observed_start": rows[0]["timestamp_iso"],
        "observed_end": rows[-1]["timestamp_iso"],
        "observed_duration_seconds": float(epochs[-1] - epochs[0]),
        "gpu_name": rows[0]["gpu_name"],
        "gpu_scope_note": (
            "utilization/temperature/power/global memory are whole-device values; "
            "tracked_gpu_memory_mib includes only project-matched compute PIDs"
        ),
        "process_memory_scope_note": (
            "tracked_rss_gib is the sum of matched process RSS and may count shared "
            "DataLoader pages more than once"
        ),
        "stage_sample_counts": dict(Counter(row["active_stage"] for row in rows)),
        "metrics": {field: _statistics(array) for field, array in values.items()},
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(4, 1, figsize=(14, 12), sharex=True, constrained_layout=True)
    axes[0].plot(elapsed_minutes, values["gpu_utilization_percent_global"], label="GPU util %")
    axes[0].set_ylabel("GPU util (%)")
    memory_axis = axes[0].twinx()
    memory_axis.plot(
        elapsed_minutes,
        values["tracked_gpu_memory_mib"] / 1024.0,
        color="#e45756",
        label="tracked VRAM GiB",
    )
    memory_axis.set_ylabel("VRAM (GiB)")
    axes[1].plot(elapsed_minutes, values["gpu_power_w"], label="power W", color="#f58518")
    axes[1].set_ylabel("Power (W)")
    temperature_axis = axes[1].twinx()
    temperature_axis.plot(
        elapsed_minutes, values["gpu_temperature_c"], label="temperature C", color="#54a24b"
    )
    temperature_axis.set_ylabel("Temperature (C)")
    axes[2].plot(elapsed_minutes, values["tracked_cpu_core_percent"], label="project CPU %")
    axes[2].plot(elapsed_minutes, values["system_cpu_percent"], label="system CPU %", alpha=0.7)
    axes[2].set_ylabel("CPU (%)")
    axes[2].legend(loc="upper right")
    axes[3].plot(elapsed_minutes, values["tracked_rss_gib"], label="project RSS GiB")
    axes[3].plot(elapsed_minutes, values["system_ram_used_gib"], label="system RAM GiB", alpha=0.7)
    axes[3].set_ylabel("RAM (GiB)")
    axes[3].set_xlabel("Observed elapsed time (minutes)")
    axes[3].legend(loc="upper right")
    for axis in axes:
        axis.grid(alpha=0.25)
    figure.suptitle("SBeA full end-to-end resource timeline", fontsize=16)
    timeline = output_dir / "resource_timeline.png"
    figure.savefig(timeline, dpi=180)
    plt.close(figure)
    result["timeline"] = str(timeline)
    report = output_dir / "resource_summary.json"
    report.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result
