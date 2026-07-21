#!/usr/bin/env python3
"""为 DLC 评估生成独立配置，不修改训练工程的原始 ``config.yaml``。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml


def write_snapshot_config(
    source: Path,
    output: Path,
    snapshot_index: int | str,
) -> Path:
    """复制 YAML 并设置 ``snapshotindex``，使用临时文件保证原子落盘。"""

    source = source.expanduser().resolve()
    output = output.expanduser().resolve()
    if source == output:
        raise ValueError("评估配置必须与训练源配置使用不同路径")
    payload = yaml.safe_load(source.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"DLC 配置根节点必须是 mapping: {source}")
    payload["snapshotindex"] = snapshot_index
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(
        yaml.safe_dump(payload, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    temporary.replace(output)
    return output


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-config", type=Path, required=True)
    parser.add_argument("--snapshot-index", required=True, help="整数、-1 或 all")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    value: int | str = args.snapshot_index
    if value != "all":
        value = int(value)
    output = write_snapshot_config(args.config, args.output_config, value)
    print(
        json.dumps(
            {
                "source_config": str(args.config.resolve()),
                "output_config": str(output),
                "source_modified": False,
                "snapshotindex": value,
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
