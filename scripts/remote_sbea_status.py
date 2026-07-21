#!/usr/bin/env python3
"""通过 SSH 在服务器端执行 Python 巡检，输出结构化 JSON。

本机仅负责把一段 Python 程序送到服务器标准输入，不在 PowerShell 中拼接
bash 变量或重定向。脚本只读取任务、日志和 GPU 状态，不会终止任何进程。
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


REMOTE_PROGRAM = r'''
import glob
import json
import os
import socket
import subprocess
import time
from pathlib import Path

request = json.loads(input())
log_root = Path(request["log_root"])
patterns = request["patterns"]
tail_lines = int(request["tail_lines"])
inspect_paths = [Path(item) for item in request["inspect_paths"]]
compact = bool(request.get("compact", False))


def read_text(path):
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        return f"<READ_ERROR:{type(exc).__name__}:{exc}>"


def process_state(pid):
    if not isinstance(pid, int) or pid <= 0:
        return {"alive": False}
    proc = Path("/proc") / str(pid)
    if not proc.exists():
        return {"alive": False}
    command = read_text(proc / "cmdline").replace("\x00", " ").strip()
    status_lines = read_text(proc / "status").splitlines()
    status_values = {}
    for line in status_lines:
        if ":" in line:
            key, value = line.split(":", 1)
            if key in {"State", "VmRSS", "Threads"}:
                status_values[key] = value.strip()
    children = read_text(proc / "task" / str(pid) / "children").strip().split()
    child_states = {}
    for child in children:
        try:
            child_states[child] = process_state(int(child))
        except (TypeError, ValueError):
            child_states[child] = {"alive": False}
    return {"alive": True, "command": command, "state": status_values, "children": child_states}


status_files = []
logs = []
pid_files = []
matched_paths = []
seen = set()
for pattern in patterns:
    for raw_path in sorted(glob.glob(str(log_root / pattern))):
        path = Path(raw_path)
        matched_paths.append(str(path))
        if path.suffix == ".log" and not path.name.endswith(".meta.log"):
            lines = read_text(path).splitlines()
            logs.append({"path": str(path), "tail": lines[-tail_lines:]})
        if path.suffix == ".pid":
            try:
                pid_value = int(read_text(path).strip())
            except ValueError:
                pid_value = None
            pid_files.append({"path": str(path), "pid": pid_value, "process": process_state(pid_value)})
        if path in seen or path.suffix != ".status":
            continue
        seen.add(path)
        prefix = path.with_suffix("")
        pid_file = prefix.with_suffix(".pid")
        log_file = prefix.with_suffix(".log")
        status = read_text(path).strip() if path.exists() else None
        pid = None
        if pid_file.exists():
            try:
                pid = int(read_text(pid_file).strip())
            except ValueError:
                pid = None
        lines = read_text(log_file).splitlines() if log_file.exists() else []
        status_files.append(
            {
                "name": prefix.name,
                "status": status,
                "pid": pid,
                "process": process_state(pid),
                "log": str(log_file) if log_file.exists() else None,
                "log_tail": lines[-tail_lines:],
                "status_mtime": path.stat().st_mtime if path.exists() else None,
            }
        )

gpu = subprocess.run(
    [
        "nvidia-smi",
        "--query-gpu=index,name,memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw,power.limit",
        "--format=csv,noheader,nounits",
    ],
    text=True,
    capture_output=True,
    check=False,
)
compute = subprocess.run(
    [
        "nvidia-smi",
        "--query-compute-apps=pid,process_name,used_memory",
        "--format=csv,noheader,nounits",
    ],
    text=True,
    capture_output=True,
    check=False,
)

mounts = subprocess.run(
    ["findmnt", "--json", "--output", "TARGET,SOURCE,FSTYPE,OPTIONS"],
    text=True,
    capture_output=True,
    check=False,
)
path_states = []
for path in inspect_paths:
    state = {
        "path": str(path),
        "exists": path.exists(),
        "is_dir": path.is_dir(),
        "is_mount": os.path.ismount(path),
    }
    if path.exists():
        try:
            stat = os.statvfs(path)
            state["free_bytes"] = stat.f_bavail * stat.f_frsize
            state["total_bytes"] = stat.f_blocks * stat.f_frsize
        except OSError as exc:
            state["stat_error"] = str(exc)
    path_states.append(state)

print(
    json.dumps(
        {
            "hostname": socket.gethostname(),
            "checked_unix": time.time(),
            "gpu": gpu.stdout.strip().splitlines(),
            "gpu_error": gpu.stderr.strip(),
            "compute_processes": compute.stdout.strip().splitlines(),
            "mounts": None if compact else (json.loads(mounts.stdout) if mounts.returncode == 0 else mounts.stderr.strip()),
            "path_states": [] if compact else path_states,
            "log_root_exists": log_root.exists(),
            "matched_paths": sorted(set(matched_paths)),
            "logs": logs,
            "pid_files": pid_files,
            "jobs": status_files,
        },
        ensure_ascii=False,
        indent=2,
    )
)
'''


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="巡检 SBeA 服务器任务和 GPU")
    parser.add_argument("--host", default="root@192.168.0.211")
    parser.add_argument("--python", default="/home/miniconda3/envs/sbea/bin/python")
    # 这是远程 Linux 路径；在 Windows 本机不能先转换成 ``WindowsPath``，否则
    # 正斜杠会变成反斜杠并导致服务器上 glob 到错误位置。
    parser.add_argument("--log-root", default="/mnt/nas/rat_analyze/SBeA/logs")
    parser.add_argument("--pattern", action="append", default=[])
    parser.add_argument("--tail-lines", type=int, default=20)
    parser.add_argument("--inspect-path", action="append", default=[])
    parser.add_argument("--compact", action="store_true", help="省略完整挂载树，便于高频巡检")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    patterns = args.pattern or ["vistr_rec11_finetune*", "*selected*e2e*", "*dlc*", "*reid*"]
    request = {
        "log_root": str(args.log_root),
        "patterns": patterns,
        "tail_lines": args.tail_lines,
        "compact": args.compact,
        "inspect_paths": args.inspect_path
        or [
            "/mnt/nas",
            "/mnt/nas/rat_analyze",
            "/mnt/nas/rat_analyze/SBeA",
            "/mnt/nas/rat_analyze/SBeA/logs",
            "/home/wk_workspace/code/SBeA",
        ],
    }
    # ``python -``会把标准输入完整读取为源码，因此把只含路径、通配符和整数的
    # 请求对象以内置字面量写入源码，而不是尝试在源码之后再读取一段标准输入。
    remote_program = REMOTE_PROGRAM.replace("request = json.loads(input())", f"request = {request!r}")
    completed = subprocess.run(
        ["ssh", args.host, args.python, "-"],
        input=remote_program,
        text=True,
        encoding="utf-8",
        capture_output=True,
        check=False,
    )
    if completed.stdout:
        sys.stdout.write(completed.stdout)
    if completed.stderr:
        sys.stderr.write(completed.stderr)
    return completed.returncode


if __name__ == "__main__":
    raise SystemExit(main())
