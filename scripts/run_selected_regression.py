#!/usr/bin/env python3
"""逐个运行仓库中可独立执行的回归脚本并汇总退出码。"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("tests", nargs="+")
    args = parser.parse_args()
    args.repo = args.repo.resolve()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    records = []
    for test in args.tests:
        path = (args.repo / test).resolve()
        if not path.is_file():
            records.append({"test": test, "return_code": 2, "error": "missing"})
            continue
        started = time.time()
        completed = subprocess.run(
            [sys.executable, str(path)],
            cwd=args.repo,
            text=True,
            capture_output=True,
            check=False,
        )
        records.append(
            {
                "test": test,
                "return_code": int(completed.returncode),
                "elapsed_seconds": time.time() - started,
                "stdout_tail": completed.stdout.splitlines()[-20:],
                "stderr_tail": completed.stderr.splitlines()[-20:],
            }
        )
    payload = {
        "success": all(item["return_code"] == 0 for item in records),
        "tests": records,
    }
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False))
    return 0 if payload["success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
