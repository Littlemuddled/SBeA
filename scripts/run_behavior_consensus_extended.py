#!/usr/bin/env python3
"""用官方 DTAK Mapper 为 900 帧输入扩展随机种子并重算严格共识。

已有 seed=42--46 成员只读复用；新增成员写到独立诊断目录。任何成员或最终
共识失败都返回非零，不修改原 E2E 失败目录，也不改变 0.9 留一法门限。
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--source-output", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--seeds", default="47,48,49,50,51,52,53,54,55,56")
    parser.add_argument("--cluster-count", type=int, default=3)
    parser.add_argument("--max-workers", type=int, default=4)
    return parser.parse_args()


def valid_member(root: Path, seed: int) -> bool:
    summary_path = root / "behavior_summary.json"
    clusters = root / "clusters.csv"
    dtak = root / "dtak_similarity.npy"
    if not summary_path.is_file() or not clusters.is_file() or not dtak.is_file():
        return False
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return (
        summary.get("parameters", {}).get("random_seed") == seed
        and summary.get("frame_count") == 900
        and summary.get("nan_count") == 0
        and int(summary.get("cluster_count", 0)) >= 1
    )


def run_member(args: argparse.Namespace, seed: int) -> dict[str, Any]:
    social = args.source_output / "stages" / "social_features" / "social_features.npz"
    segments = args.source_output / "stages" / "behavior_l2_aca" / "l2_segments.csv"
    root = args.output_root / "members" / f"seed_{seed}"
    root.mkdir(parents=True, exist_ok=True)
    if valid_member(root, seed):
        return {"seed": seed, "root": str(root), "reused": True, "return_code": 0}
    command = [
        sys.executable,
        "-m",
        "sbea_linux.behavior.atlas_cli",
        "--social-features",
        str(social),
        "--l2-segments",
        str(segments),
        "--output-dir",
        str(root),
        "--random-seed",
        str(seed),
        "--frame-neighbors",
        "199",
        "--module-neighbors",
        "199",
        "--umap-min-dist",
        "0.051",
        "--dtak-sigma",
        "1.0",
        "--density-precision",
        "0.01",
        "--density-sigma",
        "24.0",
        "--parameter-scope",
        f"rec11 finetuned VisTR+DLC extended consensus seed={seed}",
    ]
    log_path = root / "atlas.log"
    with log_path.open("w", encoding="utf-8") as handle:
        completed = subprocess.run(command, cwd=args.repo, stdout=handle, stderr=subprocess.STDOUT, check=False)
    if completed.returncode != 0 or not valid_member(root, seed):
        raise RuntimeError(f"seed={seed} 图谱失败或输出契约不完整，日志={log_path}")
    return {"seed": seed, "root": str(root), "reused": False, "return_code": 0}


def main() -> int:
    args = parse_args()
    args.repo = args.repo.resolve()
    args.source_output = args.source_output.resolve()
    args.output_root = args.output_root.resolve()
    args.output_root.mkdir(parents=True, exist_ok=True)
    seeds = [int(value.strip()) for value in args.seeds.split(",") if value.strip()]
    if len(set(seeds)) != len(seeds) or not seeds:
        raise ValueError("seeds 必须是非空且不重复的整数列表")
    social = args.source_output / "stages" / "social_features" / "social_features.npz"
    segments = args.source_output / "stages" / "behavior_l2_aca" / "l2_segments.csv"
    base = args.source_output / "stages" / "behavior_map"
    existing = [base] + [args.source_output / "stages" / "behavior_consensus" / "members" / f"seed_{seed}" for seed in range(43, 47)]
    if not social.is_file() or not segments.is_file() or not valid_member(base, 42):
        raise FileNotFoundError("原 E2E 的 social_features、l2_segments 或 seed=42 基线不完整")
    if any(not valid_member(root, seed) for root, seed in zip(existing[1:], range(43, 47))):
        raise RuntimeError("原 E2E 的 seed=43--46 成员不完整，拒绝扩展共识")

    results: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, min(args.max_workers, len(seeds)))) as pool:
        futures = [pool.submit(run_member, args, seed) for seed in seeds]
        for future in as_completed(futures):
            results.append(future.result())
    results.sort(key=lambda item: item["seed"])
    roots = existing + [Path(item["root"]) for item in results]
    consensus = args.output_root / "consensus"
    command = [sys.executable, "-m", "sbea_linux.behavior.consensus_cli"]
    for root in roots:
        command.extend(["--map-root", str(root)])
    command.extend(
        [
            "--output-dir", str(consensus),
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
    summary_path = consensus / "behavior_consensus_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.is_file() else {}
    payload = {
        "success": completed.returncode == 0 and summary.get("quality_passed") is True,
        "return_code": completed.returncode,
        "seed_count": len(roots),
        "seeds": [42, 43, 44, 45, 46] + seeds,
        "consensus_root": str(consensus),
        "summary": summary,
        "members": results,
    }
    (args.output_root / "extended_consensus_report.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False))
    return 0 if payload["success"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
