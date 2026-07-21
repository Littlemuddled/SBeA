"""在一块 GPU 上依次运行多个 SBeA YAML session。"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import yaml

from sbea_linux.pipeline.runtime import atomic_json


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """解析批处理参数。"""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, action="append", default=[])
    parser.add_argument(
        "--config-list",
        type=Path,
        help="每行一个 YAML 路径；忽略空行和以 # 开头的注释",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--stages", help="覆盖每个 session 的阶段列表")
    parser.add_argument("--output-summary", type=Path, required=True)
    parser.add_argument("--continue-on-error", action="store_true")
    return parser.parse_args(argv)


def collect_configs(args: argparse.Namespace) -> list[Path]:
    """合并命令行与清单中的配置，并拒绝重复或不存在的路径。"""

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
    """读取日志命名和结果索引所需的最小配置字段。"""

    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    return str(payload["project"]["name"]), str(payload["project"]["output_dir"])


def main(argv: list[str] | None = None) -> int:
    """串行运行配置，持续原子写摘要，失败时默认立即停止。"""

    args = parse_args(argv)
    started = time.time()
    try:
        configs = collect_configs(args)
    except (ValueError, FileNotFoundError, KeyError, yaml.YAMLError) as error:
        print(f"batch failed: {error}", file=sys.stderr)
        return 2

    results = []
    for index, config in enumerate(configs):
        project, output_dir = config_metadata(config)
        # 使用模块入口而不是仓库脚本路径，使可编辑安装和 wheel 安装行为一致。
        command = [
            sys.executable,
            "-m",
            "sbea_linux.pipeline.runner",
            "--config",
            str(config),
            "--device",
            args.device,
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
                command,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=False,
            )
        result = {
            "index": index,
            "project": project,
            "config": str(config),
            "output_dir": output_dir,
            "log": str(log_path),
            "return_code": process.returncode,
            "success": process.returncode == 0,
            "elapsed_seconds": time.time() - item_started,
        }
        results.append(result)
        atomic_json(
            args.output_summary,
            {
                "success": False,
                "complete": False,
                "device": args.device,
                "started_at": started,
                "updated_at": time.time(),
                "results": results,
            },
        )
        print(json.dumps(result, ensure_ascii=False), flush=True)
        if process.returncode != 0 and not args.continue_on_error:
            break

    success = len(results) == len(configs) and all(item["success"] for item in results)
    summary = {
        "success": success,
        "complete": len(results) == len(configs),
        "device": args.device,
        "started_at": started,
        "finished_at": time.time(),
        "config_count": len(configs),
        "processed_count": len(results),
        "results": results,
    }
    atomic_json(args.output_summary, summary)
    print(json.dumps(summary, ensure_ascii=False))
    return 0 if success else 2


if __name__ == "__main__":
    raise SystemExit(main())
