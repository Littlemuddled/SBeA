#!/usr/bin/env python3
"""将ImageNet初始化候选与作者checkpoint逐协议比较，并验收时间协议论文参考线。"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt

from sbea_linux.visualization.common import atomic_json, save_figure


def macro_accuracy(summary: dict) -> float:
    per_class = summary.get("per_class")
    if not isinstance(per_class, dict) or not per_class:
        raise RuntimeError("ReID作者参考缺少per_class")
    values = [float(item["accuracy"]) for item in per_class.values()]
    if any(not math.isfinite(value) for value in values):
        raise RuntimeError("ReID作者参考per_class含非有限数")
    return sum(values) / len(values)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--aggregate-report", type=Path, required=True)
    parser.add_argument(
        "--author-reference", action="append", required=True,
        help="重复传入NAME=/absolute/evaluation_summary.json",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--paper-temporal-macro-reference", type=float, default=0.83256)
    args = parser.parse_args()
    aggregate = json.loads(args.aggregate_report.read_text(encoding="utf-8"))
    if aggregate.get("success") is not True:
        raise RuntimeError("候选ReID多协议聚合未成功")
    candidates = {record["name"]: record for record in aggregate["records"]}
    references = {}
    for value in args.author_reference:
        if "=" not in value:
            raise ValueError("--author-reference必须为NAME=SUMMARY")
        name, path = value.split("=", 1)
        summary = json.loads(Path(path).read_text(encoding="utf-8"))
        if summary.get("success") is not True:
            raise RuntimeError(f"作者ReID参考失败: {name}")
        references[name] = summary
    if set(candidates) != set(references):
        raise RuntimeError(
            f"候选/作者ReID协议集合不同: {sorted(candidates)} vs {sorted(references)}"
        )
    checks = []
    candidate_macro = []
    author_macro = []
    names = list(candidates)
    for name in names:
        candidate = candidates[name]
        reference = references[name]
        measured_macro = float(candidate["metrics"]["macro_top1_accuracy"])
        baseline_macro = macro_accuracy(reference)
        measured_top3 = float(candidate["metrics"]["top3_accuracy"])
        baseline_top3 = float(reference["top3_accuracy"])
        checks.extend([
            {
                "protocol": name, "name": "macro_top1_vs_author",
                "measured": measured_macro, "reference": baseline_macro,
                "passed": measured_macro >= baseline_macro,
            },
            {
                "protocol": name, "name": "top3_vs_author",
                "measured": measured_top3, "reference": baseline_top3,
                "passed": measured_top3 >= baseline_top3,
            },
        ])
        if "temporal" in name:
            checks.append({
                "protocol": name, "name": "macro_top1_vs_paper_single_image_reference",
                "measured": measured_macro,
                "reference": args.paper_temporal_macro_reference,
                "passed": measured_macro >= args.paper_temporal_macro_reference,
                "scope_note": (
                    "published clip is 24s/6s rather than the paper's 4min/1min; "
                    "this is a public short-duration regression gate"
                ),
            })
        candidate_macro.append(measured_macro)
        author_macro.append(baseline_macro)
    quality_passed = all(check["passed"] for check in checks)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    positions = list(range(len(names)))
    figure, axis = plt.subplots(figsize=(12, 6), constrained_layout=True)
    axis.bar([value - 0.18 for value in positions], author_macro, 0.36, label="Author checkpoint")
    axis.bar([value + 0.18 for value in positions], candidate_macro, 0.36, label="ImageNet-init candidate")
    axis.axhline(
        args.paper_temporal_macro_reference, color="tab:red", linestyle="--",
        label="Paper single-image macro reference",
    )
    axis.set_xticks(positions, names)
    axis.set_ylim(0, 1)
    axis.set_ylabel("macro Top-1 accuracy")
    axis.set_title(f"ReID protocol quality gate: {'PASS' if quality_passed else 'FAIL'}")
    axis.grid(axis="y", alpha=0.25)
    axis.legend()
    chart = args.output_dir / "reid_protocol_quality_gate.png"
    save_figure(figure, chart)
    report = {
        "success": quality_passed,
        "quality_passed": quality_passed,
        "aggregate_report": str(args.aggregate_report),
        "paper_temporal_macro_reference": args.paper_temporal_macro_reference,
        "checks": checks,
        "output_files": [str(chart)],
    }
    atomic_json(args.output_dir / "reid_protocol_quality_gate.json", report)
    print(json.dumps(report, ensure_ascii=False))
    return 0 if quality_passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
