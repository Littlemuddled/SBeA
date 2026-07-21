#!/usr/bin/env python3
"""用Python统一启动长任务并记录PID、日志和最终退出码。

该脚本用于服务器端，避免在本机PowerShell中拼接多层SSH/bash变量。命令参数在`--`之后
原样传给子进程；脚本不会吞掉异常，子进程非零退出时状态文件也保持非零。
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="启动可追踪的Python作业")
    parser.add_argument("--status-file", type=Path, required=True)
    parser.add_argument("--pid-file", type=Path, required=True)
    parser.add_argument("--log-file", type=Path, required=True)
    parser.add_argument("--cwd", type=Path)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    command = list(args.command)
    if command[:1] == ["--"]:
        command = command[1:]
    if not command:
        raise SystemExit("--之后必须提供要执行的命令")
    for path in (args.status_file, args.pid_file, args.log_file):
        path.parent.mkdir(parents=True, exist_ok=True)
    started = time.time()
    # 仓库已有等待器把“状态文件不存在”解释为仍在运行；只有结束时才写数值状态。
    # 运行中的可观测性由pid文件、日志和.meta.json提供，避免RUNNING被误解析成失败码。
    if args.status_file.exists():
        args.status_file.unlink()
    args.pid_file.write_text(f"{os.getpid()}\n", encoding="utf-8")
    metadata = {
        "pid": os.getpid(),
        "started_unix": started,
        "command": command,
        "cwd": str(args.cwd.resolve()) if args.cwd else os.getcwd(),
    }
    args.log_file.with_suffix(args.log_file.suffix + ".meta.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return_code = 1
    try:
        with args.log_file.open("a", encoding="utf-8", buffering=1) as log:
            log.write(json.dumps({"event": "start", **metadata}, ensure_ascii=False) + "\n")
            log.flush()
            completed = subprocess.run(
                command,
                cwd=str(args.cwd.resolve()) if args.cwd else None,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=False,
            )
            return_code = int(completed.returncode)
            log.write(json.dumps({"event": "finish", "return_code": return_code, "elapsed_seconds": time.time() - started}, ensure_ascii=False) + "\n")
    except BaseException as exc:
        with args.log_file.open("a", encoding="utf-8") as log:
            log.write(json.dumps({"event": "launcher_exception", "type": type(exc).__name__, "message": str(exc)}, ensure_ascii=False) + "\n")
        return_code = 1
    args.status_file.write_text(f"{return_code}\n", encoding="utf-8")
    return return_code


if __name__ == "__main__":
    raise SystemExit(main())
