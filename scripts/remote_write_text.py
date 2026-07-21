#!/usr/bin/env python3
"""通过远端 Python 原子写入一个文本文件。

本机只发送 base64 数据和目标路径；服务器端不执行 shell，也不解析路径中的
重定向字符。该入口用于同步复现文档或小型 JSON/YAML，不用于传输视频和权重。
"""

from __future__ import annotations

import argparse
import base64
import subprocess
import sys
from pathlib import Path


REMOTE_PROGRAM = r'''
import base64
import os
from pathlib import Path

path = Path(__PATH__)
data = base64.b64decode(__DATA__.encode("ascii"))
path.parent.mkdir(parents=True, exist_ok=True)
temporary = path.with_name(path.name + ".tmp")
temporary.write_bytes(data)
os.replace(temporary, path)
print(path)
'''


def main() -> int:
    parser = argparse.ArgumentParser(description="通过远端Python原子同步小型文本文件")
    parser.add_argument("local_path", type=Path)
    parser.add_argument("remote_path")
    parser.add_argument("--host", default="root@192.168.0.211")
    parser.add_argument("--remote-python", default="/home/miniconda3/envs/sbea/bin/python")
    args = parser.parse_args()
    payload = base64.b64encode(args.local_path.read_bytes()).decode("ascii")
    source = REMOTE_PROGRAM.replace("__PATH__", repr(args.remote_path)).replace(
        "__DATA__", repr(payload)
    )
    completed = subprocess.run(
        ["ssh", args.host, args.remote_python, "-"],
        input=source,
        text=True,
        encoding="utf-8",
        capture_output=True,
        check=False,
    )
    sys.stdout.write(completed.stdout)
    sys.stderr.write(completed.stderr)
    return completed.returncode


if __name__ == "__main__":
    raise SystemExit(main())
