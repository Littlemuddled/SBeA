#!/usr/bin/env python3
"""通过远端 Python 读取日志/JSON 的尾部，避免 shell 引号和编码问题。"""

from __future__ import annotations

import argparse
import subprocess
import sys


REMOTE_PROGRAM = r'''
from pathlib import Path
path = Path(__REQUEST_PATH__)
text = path.read_text(encoding="utf-8", errors="replace")
lines = text.splitlines()
tail = int(__TAIL_LINES__)
head = int(__HEAD_LINES__)
if head > 0:
    lines = text.splitlines()
    text = "\n".join(lines[:head]) + ("\n" if lines else "")
elif tail > 0:
    text = "\n".join(lines[-tail:]) + ("\n" if lines else "")
print(text, end="")
'''


def main() -> int:
    parser = argparse.ArgumentParser(description="读取服务器文件尾部")
    parser.add_argument("path")
    parser.add_argument("--host", default="root@192.168.0.211")
    parser.add_argument("--python", default="/home/miniconda3/envs/sbea/bin/python")
    parser.add_argument("--tail-lines", type=int, default=80)
    parser.add_argument("--head-lines", type=int, default=0)
    args = parser.parse_args()
    source = (
        REMOTE_PROGRAM.replace("__REQUEST_PATH__", repr(args.path))
        .replace("__TAIL_LINES__", str(args.tail_lines))
        .replace("__HEAD_LINES__", str(args.head_lines))
    )
    completed = subprocess.run(
        ["ssh", args.host, args.python, "-"],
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
