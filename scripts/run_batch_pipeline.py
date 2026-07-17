#!/usr/bin/env python3
"""Run multiple SBeA YAML sessions sequentially on one GPU."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, action="append", default=[])
    parser.add_argument(
        "--config-list", type=Path,
        help="Text file with one YAML path per non-empty, non-comment line",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--stages", help="Optional stage override passed to every session")
    parser.add_argument("--output-summary", type=Path, required=True)
    parser.add_argument("--continue-on-error", action="store_true")
    return parser.parse_args()


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def collect_configs(args: argparse.Namespace) -> list[Path]:
    configs = list(args.config)
    if args.config_list:
        for line in args.config_list.read_text(encoding="utf-8").splitlines():
            value = line.strip()
            if value and not value.startswith("#"):
                configs.append(Path(value))
    resolved = [path.expanduser().resolve() for path in configs]
    if not resolved:
        raise ValueError("Provide at least one --config or --config-list")
    if len(set(resolved)) != len(resolved):
        raise ValueError("Batch contains duplicate config paths")
    missing = [path for path in resolved if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing batch config: {missing[0]}")
    return resolved


def config_metadata(path: Path) -> tuple[str, str]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    return str(payload["project"]["name"]), str(payload["project"]["output_dir"])


def main() -> int:
    args = parse_args()
    started = time.time()
    try:
        configs = collect_configs(args)
    except (ValueError, FileNotFoundError, KeyError, yaml.YAMLError) as error:
        print(f"batch failed: {error}", file=sys.stderr)
        return 2
    results = []
    for index, config in enumerate(configs):
        project, output_dir = config_metadata(config)
        command = [
            sys.executable, str(ROOT / "scripts" / "run_pipeline.py"),
            "--config", str(config), "--device", args.device,
        ]
        if args.stages:
            command += ["--stages", args.stages]
        log_path = args.output_summary.parent / "logs" / f"{index:04d}_{project}.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        item_started = time.time()
        with log_path.open("w", encoding="utf-8") as log:
            log.write("command=" + " ".join(command) + "\n")
            log.flush()
            process = subprocess.run(
                command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=False
            )
        result = {
            "index": index, "project": project, "config": str(config),
            "output_dir": output_dir, "log": str(log_path),
            "return_code": process.returncode, "success": process.returncode == 0,
            "elapsed_seconds": time.time() - item_started,
        }
        results.append(result)
        atomic_json(args.output_summary, {
            "success": False, "complete": False, "device": args.device,
            "started_at": started, "updated_at": time.time(), "results": results,
        })
        print(json.dumps(result, ensure_ascii=False), flush=True)
        if process.returncode != 0 and not args.continue_on_error:
            break
    success = len(results) == len(configs) and all(item["success"] for item in results)
    summary = {
        "success": success, "complete": len(results) == len(configs),
        "device": args.device, "started_at": started, "finished_at": time.time(),
        "config_count": len(configs), "processed_count": len(results), "results": results,
    }
    atomic_json(args.output_summary, summary)
    print(json.dumps(summary, ensure_ascii=False))
    return 0 if success else 2


if __name__ == "__main__":
    raise SystemExit(main())
