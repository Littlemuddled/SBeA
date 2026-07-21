"""只使用训练split选择COCA数据版本，避免用valid/test调合成参数。"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from scipy.stats import ks_2samp


TAIL_QUANTILE = 0.001


def _load_json(path: Path) -> dict[str, Any]:
    if not path.is_file() or path.stat().st_size == 0:
        raise FileNotFoundError(f"缺少非空JSON: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"JSON根节点必须是映射: {path}")
    return payload


def load_train_areas(dataset_root: Path) -> np.ndarray:
    """读取train可见面积；空RLE不会被静默转换为0面积。"""

    payload = _load_json(
        dataset_root / "annotations" / "instances_train_sub.json"
    )
    values = []
    for annotation in payload.get("annotations", []):
        segmentations = annotation.get("segmentations")
        areas = annotation.get("areas")
        if not isinstance(segmentations, list) or not isinstance(areas, list):
            raise ValueError(f"COCA train annotation lacks areas/segmentations: {dataset_root}")
        if len(segmentations) != len(areas):
            raise ValueError(f"COCA train areas/segmentations length differs: {dataset_root}")
        for segmentation, area in zip(segmentations, areas):
            if segmentation is None:
                if area not in (None, 0, 0.0):
                    raise ValueError("Null COCA train segmentation declares positive area")
                continue
            value = float(area)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"COCA train contains invalid visible area: {value}")
            values.append(value)
    result = np.asarray(values, dtype=np.float64)
    if result.size == 0:
        raise ValueError(f"COCA train has no positive visible masks: {dataset_root}")
    return result


def _quality_contract(root: Path) -> dict[str, Any]:
    summary = _load_json(root / "coca_summary.json")
    validation = _load_json(root / "validation_summary.json")
    required = (
        summary.get("success") is True
        and validation.get("success") is True
        and summary.get("source_mode") == "session_manifest"
        and summary.get("background_mode")
        == "source_session_sampled_masked_median"
        and summary.get("split_session_overlap") is False
        and validation.get("split_session_overlap") is False
        and int(validation.get("generated_frame_count", -1)) == 33718
        and int(validation.get("clip_count", -1)) == 2040
    )
    if not required:
        raise ValueError(f"COCA candidate does not satisfy the formal quality contract: {root}")
    configured = float(summary.get("minimum_visible_mask_fraction_configured", 0.0))
    observed = float(summary.get("visible_to_full_ratio_min", -1.0))
    if configured <= 0 or observed < configured:
        raise ValueError(f"COCA candidate violates visible/full ratio: {root}")
    montage = root / "coca_source_backgrounds.jpg"
    if not montage.is_file() or montage.stat().st_size == 0:
        raise FileNotFoundError(f"COCA candidate lacks source-background montage: {root}")
    return {
        "configured_minimum_visible_fraction": configured,
        "observed_minimum_visible_fraction": observed,
        "rejected_trajectory_count": int(summary["rejected_trajectory_count"]),
        "maximum_observed_trajectory_attempts": int(
            summary["maximum_observed_trajectory_attempts"]
        ),
        "validation_summary": str((root / "validation_summary.json").resolve()),
        "background_montage": str(montage.resolve()),
    }


def build_coca_selection_report(
    *,
    candidates: Iterable[tuple[str, Path]],
    author_root: Path,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """以train极端尾部为第一排序项，再比较整体KS、1%分位数和中位数。"""

    author_root = author_root.resolve()
    author = load_train_areas(author_root)
    author_quantiles = {
        "q0001": float(np.quantile(author, TAIL_QUANTILE)),
        "q01": float(np.quantile(author, 0.01)),
        "median": float(np.median(author)),
    }
    records = []
    arrays: dict[str, np.ndarray] = {"author": author}
    names: set[str] = set()
    for name, raw_root in candidates:
        if not name or name in names:
            raise ValueError(f"COCA candidate name is empty or duplicated: {name!r}")
        names.add(name)
        root = raw_root.resolve()
        contract = _quality_contract(root)
        values = load_train_areas(root)
        if values.size != author.size:
            raise ValueError(
                f"COCA candidate train mask count differs from author: {name} "
                f"{values.size} != {author.size}"
            )
        candidate_quantiles = {
            "q0001": float(np.quantile(values, TAIL_QUANTILE)),
            "q01": float(np.quantile(values, 0.01)),
            "median": float(np.median(values)),
        }
        ks = ks_2samp(values, author, alternative="two-sided", method="auto")
        deviations = {
            key: abs(math.log(candidate_quantiles[key] / author_quantiles[key]))
            for key in candidate_quantiles
        }
        # 视觉问题来自接近全遮挡的极端尾部，因此0.1%分位数预先优先于整体KS。
        ranking = [
            deviations["q0001"],
            float(ks.statistic),
            deviations["q01"],
            deviations["median"],
        ]
        records.append(
            {
                "name": name,
                "dataset_root": str(root),
                "train_mask_count": int(values.size),
                "train_minimum_area": float(values.min()),
                "train_quantiles": candidate_quantiles,
                "author_train_quantiles": author_quantiles,
                "log_ratio_absolute_deviation": deviations,
                "ks_statistic": float(ks.statistic),
                "ks_pvalue": float(ks.pvalue),
                "ranking_tuple": ranking,
                "quality_contract": contract,
            }
        )
        arrays[name] = values
    if not records:
        raise ValueError("At least one COCA candidate is required")
    selected = min(records, key=lambda item: tuple(item["ranking_tuple"]))
    return (
        {
            "success": True,
            "selection_split": "train",
            "valid_used_for_selection": False,
            "test_used_for_selection": False,
            "selection_reason": (
                "minimum train q0.1% log-ratio deviation, then KS, q1%, median"
            ),
            "author_root": str(author_root),
            "author_train_mask_count": int(author.size),
            "author_train_quantiles": author_quantiles,
            "candidate_count": len(records),
            "selected_name": selected["name"],
            "selected_dataset_root": selected["dataset_root"],
            "candidates": records,
        },
        arrays,
    )
