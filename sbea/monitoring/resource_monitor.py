"""不依赖第三方守护进程的 Linux 资源采样器。

GPU 板级利用率、温度和功耗来自 ``nvidia-smi``；属于整张卡的观测值。显存另行
按命令行中包含项目根目录的 PID 求和，尽可能区分本任务和服务器上的其他进程。
采样器只读取进程和设备状态，绝不会结束或调整任何进程。
"""

from __future__ import annotations

import csv
import os
import subprocess
import time
from collections.abc import Iterator
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


FIELD_NAMES = [
    "timestamp_iso",
    "epoch_seconds",
    "active_stage",
    "tracked_process_count",
    "tracked_cpu_core_percent",
    "tracked_rss_gib",
    "system_cpu_percent",
    "system_load_1m",
    "system_ram_used_gib",
    "system_ram_total_gib",
    "gpu_name",
    "gpu_utilization_percent_global",
    "gpu_memory_used_mib_global",
    "gpu_memory_total_mib",
    "tracked_gpu_memory_mib",
    "gpu_temperature_c",
    "gpu_power_w",
    "gpu_power_limit_w",
]


def _run(command: list[str]) -> str:
    return subprocess.run(
        command,
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    ).stdout.strip()


def _cpu_ticks() -> tuple[int, int]:
    values = Path("/proc/stat").read_text(encoding="ascii").splitlines()[0].split()
    ticks = [int(value) for value in values[1:]]
    return sum(ticks), ticks[3] + (ticks[4] if len(ticks) > 4 else 0)


def _memory_gib() -> tuple[float, float]:
    values: dict[str, int] = {}
    for line in Path("/proc/meminfo").read_text(encoding="ascii").splitlines():
        key, raw = line.split(":", 1)
        values[key] = int(raw.strip().split()[0]) * 1024
    total = values["MemTotal"]
    used = total - values["MemAvailable"]
    return used / 2**30, total / 2**30


def _iter_project_processes(project_root: str) -> Iterator[tuple[int, int, int, str]]:
    """产生 PID、CPU ticks、RSS bytes 和阶段名；进程消失时直接跳过。"""

    page_size = os.sysconf("SC_PAGE_SIZE")
    own_pid = os.getpid()
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit() or int(entry.name) == own_pid:
            continue
        pid = int(entry.name)
        try:
            command = (entry / "cmdline").read_bytes().replace(b"\0", b" ").decode(
                "utf-8", errors="replace"
            )
            if project_root not in command:
                continue
            stat = (entry / "stat").read_text(encoding="ascii")
            fields = stat[stat.rfind(")") + 2 :].split()
            cpu_ticks = int(fields[11]) + int(fields[12])
            rss_pages = int((entry / "statm").read_text(encoding="ascii").split()[1])
        except (FileNotFoundError, ProcessLookupError, PermissionError, ValueError, IndexError):
            continue
        stage = "pipeline"
        for needle, candidate in (
            ("training.segmentation.train_yolact", "yolact_train"),
            ("training.segmentation.train_vistr", "vistr_train"),
            ("training.reid.train", "reid_train"),
            ("training.pose.train", "dlc_train"),
            ("sbea.segmentation.vistr", "segmentation"),
            ("sbea.pose.inference", "pose2d"),
            ("sbea.identity.inference", "identity"),
            ("sbea.behavior.level2_aca_cli", "behavior_l2_aca"),
            ("training.evaluation.yolact", "evaluate_yolact"),
            ("training.evaluation.vistr", "evaluate_vistr"),
            ("training.evaluation.reid", "evaluate_reid"),
            ("training.evaluation.dlc", "evaluate_dlc"),
        ):
            if needle in command:
                stage = candidate
                break
        yield pid, cpu_ticks, rss_pages * page_size, stage


def _gpu_row(tracked_pids: set[int]) -> dict[str, Any]:
    fields = (
        "name,utilization.gpu,memory.used,memory.total,temperature.gpu,"
        "power.draw,power.limit"
    )
    raw = _run(
        [
            "nvidia-smi",
            f"--query-gpu={fields}",
            "--format=csv,noheader,nounits",
        ]
    ).splitlines()
    if len(raw) != 1:
        raise RuntimeError(f"资源监控当前要求恰好一张 GPU，实际行数={len(raw)}")
    parts = [value.strip() for value in raw[0].split(",")]
    if len(parts) != 7:
        raise RuntimeError(f"无法解析 nvidia-smi GPU 行: {raw[0]}")
    tracked_memory = 0.0
    try:
        processes = _run(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,used_gpu_memory",
                "--format=csv,noheader,nounits",
            ]
        )
        for line in processes.splitlines():
            if not line.strip():
                continue
            pid_text, memory_text = [value.strip() for value in line.split(",", 1)]
            if int(pid_text) in tracked_pids:
                tracked_memory += float(memory_text)
    except (subprocess.CalledProcessError, ValueError):
        # 某些驱动在没有计算进程时会返回非零；板级指标仍然有效。
        tracked_memory = 0.0
    return {
        "gpu_name": parts[0],
        "gpu_utilization_percent_global": float(parts[1]),
        "gpu_memory_used_mib_global": float(parts[2]),
        "gpu_memory_total_mib": float(parts[3]),
        "tracked_gpu_memory_mib": tracked_memory,
        "gpu_temperature_c": float(parts[4]),
        "gpu_power_w": float(parts[5]),
        "gpu_power_limit_w": float(parts[6]),
    }


def monitor_resources(
    *,
    output_csv: Path,
    project_root: str,
    stop_file: Path,
    completion_status: Path,
    interval_seconds: float = 15.0,
) -> None:
    """持续采样直到 ``stop_file`` 出现，并原子写入完成状态。"""

    if interval_seconds < 1:
        raise ValueError("interval_seconds 必须不小于 1")
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    completion_status.parent.mkdir(parents=True, exist_ok=True)
    completion_status.unlink(missing_ok=True)
    previous_total, previous_idle = _cpu_ticks()
    # 首行没有可比较时间窗，先以当前项目 ticks 为基线，避免把进程历史 CPU
    # 时间误算成第一个采样间隔的占用率。
    previous_project_ticks = sum(
        item[1] for item in _iter_project_processes(project_root)
    )
    cpu_count = os.cpu_count() or 1
    with output_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELD_NAMES)
        writer.writeheader()
        while True:
            sample_started = time.time()
            processes = list(_iter_project_processes(project_root))
            tracked_ticks = sum(item[1] for item in processes)
            tracked_rss = sum(item[2] for item in processes)
            total_ticks, idle_ticks = _cpu_ticks()
            delta_total = max(total_ticks - previous_total, 1)
            system_cpu = 100.0 * (1.0 - (idle_ticks - previous_idle) / delta_total)
            tracked_cpu = (
                100.0
                * cpu_count
                * max(tracked_ticks - previous_project_ticks, 0)
                / delta_total
            )
            previous_total, previous_idle = total_ticks, idle_ticks
            previous_project_ticks = tracked_ticks
            ram_used, ram_total = _memory_gib()
            stages = sorted({item[3] for item in processes})
            row: dict[str, Any] = {
                "timestamp_iso": datetime.now(timezone.utc).astimezone().isoformat(),
                "epoch_seconds": sample_started,
                "active_stage": "+".join(stages) if stages else "idle_or_waiting",
                "tracked_process_count": len(processes),
                "tracked_cpu_core_percent": tracked_cpu,
                "tracked_rss_gib": tracked_rss / 2**30,
                "system_cpu_percent": system_cpu,
                "system_load_1m": float(Path("/proc/loadavg").read_text().split()[0]),
                "system_ram_used_gib": ram_used,
                "system_ram_total_gib": ram_total,
            }
            row.update(_gpu_row({item[0] for item in processes}))
            writer.writerow(row)
            handle.flush()
            if stop_file.is_file():
                break
            elapsed = time.time() - sample_started
            time.sleep(max(interval_seconds - elapsed, 0.1))
    temporary = completion_status.with_suffix(completion_status.suffix + ".tmp")
    temporary.write_text("0\n", encoding="ascii")
    temporary.replace(completion_status)
