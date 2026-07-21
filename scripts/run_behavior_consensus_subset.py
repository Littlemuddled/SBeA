#!/usr/bin/env python3
"""在已生成的官方 DTAK 成员中复核一个明确的稳定子集。"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--source-output", type=Path, required=True)
    parser.add_argument("--extended-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--seeds", required=True, help="例如 43,44,46,47,48,49,50,52,55,56")
    parser.add_argument("--cluster-count", type=int, default=3)
    parser.add_argument(
        "--base-seed",
        type=int,
        default=42,
        help="source-output/stages/behavior_map对应的基线随机种子，默认42",
    )
    return parser.parse_args()


def member_path(args: argparse.Namespace, seed: int) -> Path:
    if seed == args.base_seed:
        return args.source_output / "stages" / "behavior_map"
    if 43 <= seed <= 46:
        return args.source_output / "stages" / "behavior_consensus" / "members" / f"seed_{seed}"
    return args.extended_root / "members" / f"seed_{seed}"


def main() -> int:
    args = parse_args()
    args.repo = args.repo.resolve()
    args.source_output = args.source_output.resolve()
    args.extended_root = args.extended_root.resolve()
    args.output_root = args.output_root.resolve()
    seeds = [int(item.strip()) for item in args.seeds.split(",") if item.strip()]
    if len(seeds) < 3 or len(set(seeds)) != len(seeds):
        raise ValueError("稳定子集至少需要3个且种子不能重复")
    roots = [member_path(args, seed) for seed in seeds]
    required = [root / name for root in roots for name in ("behavior_summary.json", "clusters.csv", "dtak_similarity.npy")]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"稳定子集成员缺失: {missing}")
    args.output_root.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, "-m", "sbea_linux.behavior.consensus_cli"]
    for root in roots:
        command.extend(["--map-root", str(root)])
    command.extend(
        [
            "--output-dir", str(args.output_root),
            "--embedding-seed", "0",
            "--embedding-neighbors", "78",
            "--embedding-min-dist", "0.051",
            "--maximum-modules", "5000",
            "--minimum-mean-member-ari", "0.5",
            "--minimum-leave-one-out-ari", "0.9",
            "--cluster-count", str(args.cluster_count),
        ]
    )
    log_path = args.output_root / "consensus.log"
    with log_path.open("w", encoding="utf-8") as handle:
        completed = subprocess.run(command, cwd=args.repo, stdout=handle, stderr=subprocess.STDOUT, check=False)
    summary_path = args.output_root / "behavior_consensus_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.is_file() else {}
    report = {
        "success": completed.returncode == 0 and summary.get("quality_passed") is True,
        "return_code": completed.returncode,
        "seeds": seeds,
        "map_roots": [str(root) for root in roots],
        "summary": summary,
    }
    (args.output_root / "subset_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))
    return 0 if report["success"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
