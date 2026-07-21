#!/usr/bin/env python3
"""复制已完成上游阶段并建立稳定共识的可续跑 E2E 分支。"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import yaml


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-config", type=Path, required=True)
    parser.add_argument("--source-output", type=Path, required=True)
    parser.add_argument("--extended-root", type=Path, required=True)
    parser.add_argument("--target-config", type=Path, required=True)
    parser.add_argument("--target-output", type=Path, required=True)
    parser.add_argument("--target-cache", type=Path, required=True)
    parser.add_argument("--project-name", required=True)
    parser.add_argument("--seeds", required=True)
    parser.add_argument(
        "--base-seed",
        type=int,
        default=42,
        help="source-output/stages/behavior_map对应的基线随机种子，默认42",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    seeds = [int(item.strip()) for item in args.seeds.split(",") if item.strip()]
    if len(seeds) < 3 or len(seeds) % 2 == 0 or len(set(seeds)) != len(seeds):
        raise ValueError("共识种子必须是奇数个、至少3个且不重复")
    args.target_output.mkdir(parents=True, exist_ok=True)
    # 复制上游真实产物但跳过旧根manifest；新的配置指纹和外部输入指纹由
    # run_pipeline.py 重新写入，避免把旧失败分支伪装成新配置的成功运行。
    shutil.copytree(
        args.source_output,
        args.target_output,
        dirs_exist_ok=True,
        ignore=shutil.ignore_patterns("manifest.json"),
    )
    target_members = args.target_output / "stages" / "behavior_consensus" / "members"
    target_members.mkdir(parents=True, exist_ok=True)
    copied_members = []
    for seed in seeds:
        if seed == args.base_seed:
            source_member = args.source_output / "stages" / "behavior_map"
        elif seed <= 46:
            source_member = args.source_output / "stages" / "behavior_consensus" / "members" / f"seed_{seed}"
        else:
            source_member = args.extended_root / "members" / f"seed_{seed}"
        if not source_member.is_dir():
            raise FileNotFoundError(f"共识成员目录缺失: seed={seed} path={source_member}")
        target_member = target_members / f"seed_{seed}"
        shutil.copytree(source_member, target_member, dirs_exist_ok=True)
        copied_members.append({"seed": seed, "source": str(source_member), "target": str(target_member)})

    payload = yaml.safe_load(args.source_config.read_text(encoding="utf-8"))
    payload["project"] = {
        "name": args.project_name,
        "output_dir": str(args.target_output),
        "cache_dir": str(args.target_cache),
        "resume": True,
    }
    payload["behavior"]["consensus"]["seeds"] = seeds
    # pipeline 契约要求 consensus 包含 map 基线 seed。把基线设为稳定子集
    # 第一个成员，续跑时会真实重算 behavior_map，而不是把 seed=42 的旧
    # 输出冒充成新的基线。
    payload["behavior"]["map"]["random_seed"] = seeds[0]
    old_map_status = args.target_output / "stages" / "behavior_map" / "status.json"
    if old_map_status.is_file():
        backup_status = old_map_status.with_name("status.previous_random_seed.json")
        if not backup_status.exists():
            old_map_status.rename(backup_status)
    args.target_config.parent.mkdir(parents=True, exist_ok=True)
    args.target_config.write_text(yaml.safe_dump(payload, sort_keys=False, allow_unicode=True), encoding="utf-8")
    manifest = {
        "source_config": str(args.source_config),
        "source_output": str(args.source_output),
        "extended_root": str(args.extended_root),
        "target_config": str(args.target_config),
        "target_output": str(args.target_output),
        "seeds": seeds,
        "copied_members": copied_members,
        "old_manifest_excluded": True,
        "behavior_map_status_invalidated": str(old_map_status),
    }
    manifest_path = args.target_output / "stable_consensus_preparation.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
