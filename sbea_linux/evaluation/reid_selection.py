"""ReID修复消融的valid-only选模与质量门禁。"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Iterable

from sbea_linux.evaluation.reid_protocols import validate_reid_protocol_result


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file() or path.stat().st_size == 0:
        raise RuntimeError(f"ReID选模输入缺失或为空: {path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise RuntimeError(f"ReID选模JSON根节点不是对象: {path}")
    return value


def _macro_accuracy(summary: dict[str, Any], *, source: str) -> float:
    per_class = summary.get("per_class")
    class_names = summary.get("class_names")
    if not isinstance(per_class, dict) or set(per_class) != set(class_names or []):
        raise RuntimeError(f"{source}的per_class与class_names不一致")
    values = [float(per_class[name]["accuracy"]) for name in class_names]
    if not values or any(not math.isfinite(value) for value in values):
        raise RuntimeError(f"{source}的逐身份准确率无效")
    return sum(values) / len(values)


def _author_metrics(path: Path) -> dict[str, float]:
    summary = _read_json(path)
    if summary.get("success") is not True:
        raise RuntimeError("作者ReID验证控制没有声明成功")
    top1 = float(summary.get("top1_accuracy", math.nan))
    top3 = float(summary.get("top3_accuracy", math.nan))
    if not math.isfinite(top1) or not math.isfinite(top3):
        raise RuntimeError("作者ReID验证控制指标无效")
    return {
        "top1_accuracy": top1,
        "top3_accuracy": top3,
        "macro_top1_accuracy": _macro_accuracy(summary, source="作者ReID验证控制"),
    }


def _validation_manifest_contract(path: Path) -> dict[str, Any]:
    """对选模真正共享的验证集做内容指纹，而不是比较完整训练清单路径。"""

    resolved = path.resolve()
    if not resolved.is_file() or resolved.stat().st_size == 0:
        raise RuntimeError(f"ReID候选manifest缺失或为空: {resolved}")
    with resolved.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if set(reader.fieldnames or []) != {"path", "label", "split"}:
            raise RuntimeError(f"ReID候选manifest列必须是path,label,split: {resolved}")
        validation_rows = [
            (row["path"], row["label"], row["split"])
            for row in reader
            if row["split"] == "val"
        ]
    if not validation_rows:
        raise RuntimeError(f"ReID候选manifest没有val样本: {resolved}")
    canonical_rows = sorted(validation_rows)
    if len(set(canonical_rows)) != len(canonical_rows):
        raise RuntimeError(f"ReID候选manifest的val样本存在重复: {resolved}")
    payload = json.dumps(
        canonical_rows, ensure_ascii=True, separators=(",", ":")
    ).encode("utf-8")
    class_counts: dict[str, int] = {}
    for _, label, _ in canonical_rows:
        class_counts[label] = class_counts.get(label, 0) + 1
    return {
        "manifest": str(resolved),
        "split": "val",
        "row_count": len(canonical_rows),
        "class_counts": dict(sorted(class_counts.items())),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }


def build_reid_repair_selection_report(
    variants: Iterable[tuple[str, Path]],
    *,
    author_summary: Path,
    paper_temporal_macro_reference: float = 0.83256,
    author_training_macro_reference: float | None = None,
    author_training_reference_source: str | None = None,
    minimum_author_fraction: float = 1.0,
) -> dict[str, Any]:
    """在同一个时间隔离valid协议上选出最佳修复方案。

    该函数不接受跨会话测试结果，因此报告可以证明20cm外部会话没有参与选模。
    候选允许使用不同训练数据（例如人工标注与伪标签消融），但必须共享内容完全相同的
    val样本和标签，防止用不同验证划分比较超参数。
    """

    if not 0 < paper_temporal_macro_reference <= 1:
        raise ValueError("paper_temporal_macro_reference必须在(0, 1]内")
    if not 0 < minimum_author_fraction <= 1:
        raise ValueError("minimum_author_fraction必须在(0, 1]内")
    if author_training_macro_reference is not None and not (
        0 < author_training_macro_reference <= 1
    ):
        raise ValueError("author_training_macro_reference必须在(0, 1]内")

    records: list[dict[str, Any]] = []
    names: set[str] = set()
    manifests: set[str] = set()
    validation_contracts: list[dict[str, Any]] = []
    for name, root in variants:
        normalized_name = name.strip()
        resolved_root = root.resolve()
        if not normalized_name or normalized_name in names:
            raise ValueError(f"ReID候选名称为空或重复: {name!r}")
        names.add(normalized_name)
        protocol = validate_reid_protocol_result(normalized_name, resolved_root)
        training = _read_json(resolved_root / "training_summary.json")
        hyperparameters = training.get("training_hyperparameters")
        if not isinstance(hyperparameters, dict) or not hyperparameters:
            raise RuntimeError(f"ReID候选缺少完整训练超参数: {normalized_name}")
        manifest = str(Path(protocol["manifest"]).resolve())
        manifests.add(manifest)
        validation_contract = _validation_manifest_contract(Path(manifest))
        if protocol["image_count"] != validation_contract["row_count"]:
            raise RuntimeError(
                f"ReID候选评价样本数与manifest的val行数不一致: {normalized_name} "
                f"evaluation={protocol['image_count']} "
                f"manifest={validation_contract['row_count']}"
            )
        if set(protocol["per_class"]) != set(validation_contract["class_counts"]):
            raise RuntimeError(
                f"ReID候选评价身份与manifest的val身份不一致: {normalized_name}"
            )
        validation_contracts.append(validation_contract)
        records.append(
            {
                "name": normalized_name,
                "root": str(resolved_root),
                "checkpoint": str((resolved_root / "best_model_state.pt").resolve()),
                "manifest": manifest,
                "validation_manifest_contract": validation_contract,
                "epochs": protocol["epochs"],
                "training_elapsed_seconds": protocol["training_elapsed_seconds"],
                "metrics": protocol["metrics"],
                "training_hyperparameters": hyperparameters,
                "visual_files": protocol["visual_files"],
            }
        )
    if not records:
        raise ValueError("至少需要一个ReID修复候选")
    validation_keys = {
        (
            contract["row_count"],
            tuple(contract["class_counts"].items()),
            contract["sha256"],
        )
        for contract in validation_contracts
    }
    if len(validation_keys) != 1:
        raise RuntimeError(
            "ReID候选没有使用内容完全相同的val样本和标签: "
            + json.dumps(validation_contracts, ensure_ascii=False)
        )

    # 主排序指标为类别宏平均Top-1；平局时依次比较总体Top-1和Top-3。
    ranked = sorted(
        records,
        key=lambda item: (
            item["metrics"]["macro_top1_accuracy"],
            item["metrics"]["top1_accuracy"],
            item["metrics"]["top3_accuracy"],
        ),
        reverse=True,
    )
    selected = ranked[0]
    author = _author_metrics(author_summary.resolve())
    measured = selected["metrics"]["macro_top1_accuracy"]
    checks = [
        {
            "name": "selected_macro_top1_vs_paper_reference",
            "measured": measured,
            "reference": paper_temporal_macro_reference,
            "selection_gate": True,
            "passed": measured >= paper_temporal_macro_reference,
        },
    ]
    if author_training_macro_reference is not None:
        checks.append(
            {
                "name": "selected_macro_top1_vs_author_training_csv",
                "measured": measured,
                "reference": author_training_macro_reference,
                "reference_source": author_training_reference_source,
                "required_fraction": minimum_author_fraction,
                "required_value": author_training_macro_reference * minimum_author_fraction,
                "selection_gate": True,
                "passed": measured >= author_training_macro_reference * minimum_author_fraction,
            }
        )
    # 作者checkpoint由未公开的72,000张训练图训练，在公开最后6秒上的结果保留为控制，
    # 但不能用它要求仅有十分之一公开数据的候选超过论文正式1分钟valid指标。
    checks.append(
        {
            "name": "selected_macro_top1_vs_author_checkpoint_short_clip_diagnostic",
            "measured": measured,
            "reference": author["macro_top1_accuracy"],
            "selection_gate": False,
            "passed": measured >= author["macro_top1_accuracy"],
        }
    )
    quality_passed = all(
        check["passed"] for check in checks if check["selection_gate"]
    )
    return {
        "success": True,
        "quality_passed": quality_passed,
        "selection_split": "50cm temporal holdout validation",
        "selection_metric": "macro_top1_accuracy",
        "test_used_for_selection": False,
        "cross_session_used_for_selection": False,
        "shared_manifest": next(iter(manifests)) if len(manifests) == 1 else None,
        "candidate_manifests": sorted(manifests),
        "shared_validation_manifest_fingerprint": {
            key: validation_contracts[0][key]
            for key in ("split", "row_count", "class_counts", "sha256")
        },
        "paper_temporal_macro_reference": paper_temporal_macro_reference,
        "author_training_macro_reference": author_training_macro_reference,
        "author_training_reference_source": author_training_reference_source,
        "minimum_author_fraction": minimum_author_fraction,
        "author_valid_metrics": author,
        "selected_name": selected["name"],
        "selected_checkpoint": selected["checkpoint"],
        "selected_hyperparameters": selected["training_hyperparameters"],
        "checks": checks,
        "candidates": ranked,
    }
