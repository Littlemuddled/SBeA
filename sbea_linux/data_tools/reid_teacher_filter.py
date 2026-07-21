"""根据已审计教师预测构建无冲突的ReID蒸馏manifest。"""

from __future__ import annotations

import csv
import hashlib
import json
import os
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(4 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def _read_bool(value: str) -> bool:
    if value == "True":
        return True
    if value == "False":
        return False
    raise RuntimeError(f"教师对齐CSV含非法布尔值: {value}")


def build_teacher_consistent_reid_manifest(
    *,
    source_manifest: Path,
    alignment_summary: Path,
    alignment_predictions: Path,
    output_dir: Path,
    pseudolabel_group: str = "pseudolabel",
    minimum_confidence: float = 0.0,
) -> dict[str, Any]:
    """保留全部人工数据，仅接受与教师一致的伪标签训练图。

    验证集不读取教师预测，也不参与筛选；这样候选仍只能在训练结束后使用同一
    人工valid选模。``minimum_confidence=0``表示只去除明确冲突，不额外制造类别失衡。
    """

    if not pseudolabel_group.strip() or not 0 <= minimum_confidence <= 1:
        raise ValueError("伪标签分组必须非空，置信度阈值必须在[0,1]")
    source_manifest = source_manifest.resolve()
    alignment_summary = alignment_summary.resolve()
    alignment_predictions = alignment_predictions.resolve()
    for path in (source_manifest, alignment_summary, alignment_predictions):
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(path)

    source_rows = list(csv.DictReader(source_manifest.open(encoding="utf-8")))
    if not source_rows or set(source_rows[0]) != {"path", "label", "split"}:
        raise RuntimeError("教师一致筛选源manifest列无效")
    if any(row["split"] not in {"train", "val"} for row in source_rows):
        raise RuntimeError("教师一致筛选只接受train/val源manifest")
    source_sha = _sha256(source_manifest)
    audit = json.loads(alignment_summary.read_text(encoding="utf-8"))
    if audit.get("success") is not True or audit.get("manifest_sha256") != source_sha:
        raise RuntimeError("教师对齐摘要没有通过或源manifest指纹不一致")

    prediction_rows = list(
        csv.DictReader(alignment_predictions.open(encoding="utf-8"))
    )
    expected_columns = {
        "path", "group", "label", "teacher_prediction", "confidence", "match"
    }
    if not prediction_rows or set(prediction_rows[0]) != expected_columns:
        raise RuntimeError("教师对齐逐样本CSV列无效")
    by_path: dict[str, dict[str, str]] = {}
    for row in prediction_rows:
        if row["path"] in by_path:
            raise RuntimeError(f"教师对齐CSV路径重复: {row['path']}")
        confidence = float(row["confidence"])
        if not np.isfinite(confidence) or not 0 <= confidence <= 1:
            raise RuntimeError(f"教师对齐CSV置信度无效: {row['path']}")
        _read_bool(row["match"])
        by_path[row["path"]] = row

    train_rows = [row for row in source_rows if row["split"] == "train"]
    val_rows = [row for row in source_rows if row["split"] == "val"]
    if set(by_path) != {row["path"] for row in train_rows}:
        raise RuntimeError("教师对齐CSV必须逐路径完整覆盖train，且不能包含valid")
    retained_train: list[dict[str, str]] = []
    records = []
    for row in train_rows:
        prediction = by_path[row["path"]]
        if prediction["label"] != row["label"]:
            raise RuntimeError(f"教师对齐标签与源manifest不一致: {row['path']}")
        is_pseudo = prediction["group"] == pseudolabel_group
        teacher_matches = _read_bool(prediction["match"])
        confidence = float(prediction["confidence"])
        keep = (not is_pseudo) or (
            teacher_matches and confidence >= minimum_confidence
        )
        if keep:
            retained_train.append(row)
        records.append(
            {
                "label": row["label"],
                "group": prediction["group"],
                "kept": keep,
                "teacher_matches": teacher_matches,
                "confidence": confidence,
            }
        )

    classes = sorted({row["label"] for row in source_rows})
    retained_classes = {row["label"] for row in retained_train}
    val_classes = {row["label"] for row in val_rows}
    if retained_classes != set(classes) or val_classes != set(classes):
        raise RuntimeError("教师一致筛选后train或valid没有覆盖全部身份")
    output_rows = [*retained_train, *val_rows]
    if len({row["path"] for row in output_rows}) != len(output_rows):
        raise RuntimeError("教师一致筛选输出存在路径重复")

    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = output_dir / "manifest.csv"
    temporary_manifest = manifest.with_suffix(".csv.tmp")
    with temporary_manifest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["path", "label", "split"])
        writer.writeheader()
        writer.writerows(output_rows)
    os.replace(temporary_manifest, manifest)

    manual_counts = Counter(
        record["label"]
        for record in records
        if record["group"] != pseudolabel_group
    )
    pseudo_kept = Counter(
        record["label"]
        for record in records
        if record["group"] == pseudolabel_group and record["kept"]
    )
    pseudo_rejected = Counter(
        record["label"]
        for record in records
        if record["group"] == pseudolabel_group and not record["kept"]
    )
    positions = np.arange(len(classes))
    figure, axes = plt.subplots(1, 2, figsize=(15, 5), constrained_layout=True)
    axes[0].bar(
        positions,
        [manual_counts[name] for name in classes],
        label="Manual train",
    )
    axes[0].bar(
        positions,
        [pseudo_kept[name] for name in classes],
        bottom=[manual_counts[name] for name in classes],
        label="Teacher-consistent pseudo",
    )
    axes[0].set(
        title="Retained ReID train samples",
        xlabel="identity",
        ylabel="images",
        xticks=positions,
        xticklabels=classes,
    )
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.25)
    axes[1].bar(
        positions,
        [pseudo_kept[name] for name in classes],
        label="kept",
    )
    axes[1].bar(
        positions,
        [pseudo_rejected[name] for name in classes],
        bottom=[pseudo_kept[name] for name in classes],
        label="rejected conflict/low confidence",
    )
    axes[1].set(
        title="Pseudo-label filtering audit",
        xlabel="identity",
        ylabel="images",
        xticks=positions,
        xticklabels=classes,
    )
    axes[1].legend()
    axes[1].grid(axis="y", alpha=0.25)
    chart = output_dir / "teacher_consistent_manifest.png"
    figure.savefig(chart, dpi=170)
    plt.close(figure)
    image = cv2.imread(str(chart), cv2.IMREAD_COLOR)
    if image is None or image.size == 0 or float(image.std()) < 1e-3:
        raise RuntimeError(f"教师一致ReID数据图无效: {chart}")

    pseudo_records = [
        record for record in records if record["group"] == pseudolabel_group
    ]
    summary = {
        "success": True,
        "selection_scope": "train_only_teacher_consistency_filter",
        "validation_used_for_filtering": False,
        "source_manifest": str(source_manifest),
        "source_manifest_sha256": source_sha,
        "alignment_summary": str(alignment_summary),
        "alignment_predictions": str(alignment_predictions),
        "pseudolabel_group": pseudolabel_group,
        "minimum_confidence": minimum_confidence,
        "source_train_count": len(train_rows),
        "retained_train_count": len(retained_train),
        "validation_count": len(val_rows),
        "manual_train_count": sum(manual_counts.values()),
        "pseudolabel_source_count": len(pseudo_records),
        "pseudolabel_retained_count": sum(pseudo_kept.values()),
        "pseudolabel_rejected_count": sum(pseudo_rejected.values()),
        "pseudolabel_teacher_match_fraction": float(
            np.mean([record["teacher_matches"] for record in pseudo_records])
        ),
        "class_counts": {
            "manual_train": dict(manual_counts),
            "pseudolabel_retained": dict(pseudo_kept),
            "pseudolabel_rejected": dict(pseudo_rejected),
            "validation": dict(Counter(row["label"] for row in val_rows)),
        },
        "manifest": str(manifest),
        "manifest_sha256": _sha256(manifest),
        "output_files": [str(manifest), str(chart)],
    }
    summary_path = output_dir / "dataset_summary.json"
    temporary = summary_path.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    os.replace(temporary, summary_path)
    return summary
