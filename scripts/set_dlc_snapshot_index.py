#!/usr/bin/env python3
"""原子更新 DLC config.yaml 的 snapshotindex。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--output-config",
        type=Path,
        help="写入独立配置；省略时保持旧行为原子更新--config",
    )
    parser.add_argument("--snapshot-index", required=True, help="整数、-1或all")
    args = parser.parse_args()
    config = args.config.resolve()
    payload = yaml.safe_load(config.read_text(encoding="utf-8"))
    value = args.snapshot_index
    if value != "all":
        value = int(value)
    payload["snapshotindex"] = value
    output = args.output_config.resolve() if args.output_config else config
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(
        yaml.safe_dump(payload, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )
    temporary.replace(output)
    print(
        json.dumps(
            {
                "source_config": str(config),
                "output_config": str(output),
                "source_modified": output == config,
                "snapshotindex": value,
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
