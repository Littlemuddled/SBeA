#!/usr/bin/env python3
"""长任务资源采样命令行入口。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sbea_linux.monitoring import monitor_resources


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--project-root", required=True)
    parser.add_argument("--stop-file", type=Path, required=True)
    parser.add_argument("--completion-status", type=Path, required=True)
    parser.add_argument("--interval-seconds", type=float, default=15.0)
    args = parser.parse_args()
    monitor_resources(
        output_csv=args.output_csv,
        project_root=args.project_root,
        stop_file=args.stop_file,
        completion_status=args.completion_status,
        interval_seconds=args.interval_seconds,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
