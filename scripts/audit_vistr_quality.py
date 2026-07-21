#!/usr/bin/env python3
"""用作者同协议valid结果验收候选VisTR，test不参与调参和选模。"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402


METRICS = (
    ("mean_matched_iou", "Matched IoU"),
    ("mean_matched_dice", "Matched Dice"),
    ("recall_iou50", "IoU50 recall"),
)


def _load(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if value.get("success") is not True or value.get("split") != "valid":
        raise RuntimeError(f"只接受成功的VisTR valid摘要: {path}")
    return value


def _finite(value: object, label: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise RuntimeError(f"指标不是有限数: {label}={value}")
    return number


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--minimum-reference-fraction", type=float, default=1.0)
    parser.add_argument(
        "--maximum-area-median-relative-deviation", type=float, default=0.2
    )
    args = parser.parse_args()
    if not 0 < args.minimum_reference_fraction <= 1:
        raise ValueError("minimum-reference-fraction必须在(0,1]内")
    if not 0 <= args.maximum_area_median_relative_deviation < 1:
        raise ValueError("面积中位数相对偏差必须在[0,1)内")
    candidate = _load(args.candidate)
    reference = _load(args.reference)
    for field in ("dataset_root", "annotation", "frame_count", "target_instance_count"):
        if candidate.get(field) != reference.get(field):
            raise RuntimeError(f"候选与参考协议不一致: {field}")

    checks = []
    candidate_values: list[float] = []
    reference_values: list[float] = []
    labels: list[str] = []
    for key, label in METRICS:
        measured = _finite(candidate[key], f"candidate.{key}")
        baseline = _finite(reference[key], f"reference.{key}")
        threshold = baseline * args.minimum_reference_fraction
        checks.append(
            {
                "name": key,
                "measured": measured,
                "reference": baseline,
                "threshold": threshold,
                "passed": measured >= threshold,
            }
        )
        candidate_values.append(measured)
        reference_values.append(baseline)
        labels.append(label)

    measured_area = _finite(
        candidate["matched_area_ratio"]["median"], "candidate.area_median"
    )
    reference_area = _finite(
        reference["matched_area_ratio"]["median"], "reference.area_median"
    )
    deviation = abs(measured_area / reference_area - 1.0)
    checks.append(
        {
            "name": "matched_area_ratio_median_relative_deviation",
            "measured": deviation,
            "reference_area_ratio_median": reference_area,
            "candidate_area_ratio_median": measured_area,
            "threshold": args.maximum_area_median_relative_deviation,
            "passed": deviation <= args.maximum_area_median_relative_deviation,
        }
    )
    candidate_empty = int(candidate["empty_prediction_count"])
    reference_empty = int(reference["empty_prediction_count"])
    checks.append(
        {
            "name": "empty_prediction_count",
            "measured": candidate_empty,
            "reference": reference_empty,
            "threshold": reference_empty,
            "passed": candidate_empty <= reference_empty,
        }
    )
    quality_passed = all(check["passed"] for check in checks)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(10.5, 5.5), constrained_layout=True)
    positions = list(range(len(labels)))
    axis.bar(
        [value - 0.2 for value in positions],
        reference_values,
        width=0.4,
        label="Author epoch14 reference",
        color="#4c78a8",
    )
    axis.bar(
        [value + 0.2 for value in positions],
        candidate_values,
        width=0.4,
        label="Candidate",
        color="#f58518",
    )
    axis.set_xticks(positions, labels)
    axis.set_ylim(0, 1)
    axis.set_ylabel("Measured value")
    axis.set_title(
        f"VisTR Valid Quality Gate: {'PASS' if quality_passed else 'FAIL'}"
    )
    axis.legend()
    axis.grid(axis="y", alpha=0.25)
    plot = args.output_dir / "vistr_valid_quality_gate.png"
    figure.savefig(plot, dpi=180)
    plt.close(figure)
    result = {
        "success": quality_passed,
        "scope": "valid split only; test is excluded from tuning and checkpoint selection",
        "candidate": str(args.candidate),
        "reference": str(args.reference),
        "checks": checks,
        "confidence_note": (
            "confidence saturation is diagnostic only because both author and failed "
            "candidate checkpoints saturate near one"
        ),
        "candidate_confidence_saturation_rate_ge_0_99": _finite(
            candidate["confidence_saturation_rate_ge_0_99"], "candidate.confidence"
        ),
        "reference_confidence_saturation_rate_ge_0_99": _finite(
            reference["confidence_saturation_rate_ge_0_99"], "reference.confidence"
        ),
        "output_files": [plot.name],
    }
    report = args.output_dir / "vistr_valid_quality_gate.json"
    report.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False))
    return 0 if quality_passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
