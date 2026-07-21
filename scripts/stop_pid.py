#!/usr/bin/env python3
"""向指定PID发送信号；仅用于停止已明确属于本任务的进程。"""

from __future__ import annotations

import argparse
import os
import signal


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pid", type=int, required=True)
    parser.add_argument("--signal", default="TERM", choices=("TERM", "INT"))
    args = parser.parse_args()
    signum = signal.SIGTERM if args.signal == "TERM" else signal.SIGINT
    os.kill(args.pid, signum)
    print(f"sent={args.signal} pid={args.pid}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
