#!/usr/bin/env python3
"""通过 SSH 启动服务器端 Python 长任务，不依赖远端 shell/nohup 拼接。

调用端传入完整的参数数组；远端小程序使用 ``start_new_session`` 脱离 SSH 会话，
并调用仓库已有的 ``run_job_with_status.py`` 记录状态、PID、日志和退出码。
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys


REMOTE_PROGRAM = r'''
import json
import subprocess
import sys

request = __REQUEST__
launcher = request["launcher"]
launcher_args = [
    sys.executable,
    launcher,
    "--status-file", request["status_file"],
    "--pid-file", request["pid_file"],
    "--log-file", request["log_file"],
    "--cwd", request["cwd"],
    "--",
    *request["command"],
]
with open(request["bootstrap_log"], "a", encoding="utf-8") as handle:
    handle.write(json.dumps({"event": "start_launcher", "command": launcher_args}, ensure_ascii=False) + "\n")
process = subprocess.Popen(
    launcher_args,
    cwd=request["cwd"],
    stdin=subprocess.DEVNULL,
    stdout=subprocess.DEVNULL,
    stderr=subprocess.DEVNULL,
    start_new_session=True,
    close_fds=True,
)
with open(request["bootstrap_log"], "a", encoding="utf-8") as handle:
    handle.write(json.dumps({"event": "launcher_started", "pid": process.pid}, ensure_ascii=False) + "\n")
print(json.dumps({"pid": process.pid, "status_file": request["status_file"], "log_file": request["log_file"]}, ensure_ascii=False))
'''


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="启动服务器端 Python 长任务")
    parser.add_argument("--host", default="root@192.168.0.211")
    parser.add_argument("--remote-python", default="/home/miniconda3/envs/sbea/bin/python")
    parser.add_argument("--cwd", required=True, help="Linux 服务器工作目录")
    parser.add_argument("--status-file", required=True)
    parser.add_argument("--pid-file", required=True)
    parser.add_argument("--log-file", required=True)
    parser.add_argument("--bootstrap-log", required=True)
    # 显式参数名比依赖 PowerShell 对 ``--`` 的透传稳定；其后的所有值原样
    # 组成服务器端命令，即使其中包含 ``--repo`` 等选项也不会被本脚本解析。
    parser.add_argument("--job-command", nargs=argparse.REMAINDER, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    command = list(args.job_command)
    if not command:
        raise SystemExit("必须在 -- 之后提供服务器端 Python 命令")
    request = {
        "launcher": "/home/wk_workspace/code/SBeA/scripts/run_job_with_status.py",
        "cwd": args.cwd,
        "status_file": args.status_file,
        "pid_file": args.pid_file,
        "log_file": args.log_file,
        "bootstrap_log": args.bootstrap_log,
        "command": command,
    }
    source = REMOTE_PROGRAM.replace("__REQUEST__", repr(request))
    completed = subprocess.run(
        ["ssh", args.host, args.remote_python, "-"],
        input=source,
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
