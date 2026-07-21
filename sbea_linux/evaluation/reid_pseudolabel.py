"""独立验收社会视频ReID伪标签数据，不复用生成器的成功判断。"""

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

from sbea_linux.data_tools.reid_pseudolabel import LABEL_SOURCE

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402


def _json(path: Path) -> dict[str, Any]:
    if not path.is_file() or path.stat().st_size == 0:
        raise RuntimeError(f"缺少非空ReID伪标签JSON: {path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise RuntimeError(f"ReID伪标签JSON根节点不是对象: {path}")
    return value


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows or set(rows[0]) != {"path", "label", "split"}:
        raise RuntimeError(f"ReID伪标签manifest列无效: {path}")
    return rows


def _file_fingerprint(path: Path) -> dict[str, Any]:
    """读取文件内容指纹；权限错误必须原样暴露，不能退化为只检查文件大小。"""

    path = path.resolve()
    if not path.is_file() or path.stat().st_size == 0:
        raise RuntimeError(f"ReID伪标签参考副本缺失或为空: {path}")
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(4 * 1024 * 1024):
            digest.update(block)
    return {
        "path": str(path),
        "size_bytes": path.stat().st_size,
        "sha256": digest.hexdigest(),
    }


def _decode_image(path: Path, expected_size: int | None) -> dict[str, Any]:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None or image.size == 0:
        raise RuntimeError(f"ReID训练图片无法解码: {path}")
    if expected_size is not None and image.shape[:2] != (expected_size, expected_size):
        raise RuntimeError(
            f"ReID伪标签图片尺寸{image.shape[:2]} != "
            f"{(expected_size, expected_size)}: {path}"
        )
    deviation = float(image.std())
    if deviation <= 1.0:
        raise RuntimeError(f"ReID训练图片疑似空白常量图: {path}")
    return {"width": int(image.shape[1]), "height": int(image.shape[0]), "std": deviation}


def _dashboard(
    *, counts: dict[str, Counter], sessions: list[dict[str, Any]], output: Path
) -> None:
    labels = sorted(set(counts["train"]) | set(counts["val"]))
    figure, axes = plt.subplots(2, 1, figsize=(14, 9), constrained_layout=True)
    x = np.arange(len(labels))
    axes[0].bar(x - 0.2, [counts["train"][label] for label in labels], 0.4, label="train")
    axes[0].bar(x + 0.2, [counts["val"][label] for label in labels], 0.4, label="manual val")
    axes[0].set_xticks(x, labels)
    axes[0].set(title="ReID combined manifest class counts", ylabel="images")
    axes[0].legend()
    names = [str(item["name"]) for item in sessions]
    fractions = [float(item["acceptance_fraction"]) for item in sessions]
    axes[1].bar(names, fractions, color="#2f7d65")
    axes[1].set_ylim(0, 1.05)
    axes[1].set(title="High-confidence geometric mapping acceptance", ylabel="fraction")
    axes[1].tick_params(axis="x", rotation=15)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=170)
    plt.close(figure)
    _decode_image(output, None)


def validate_reid_pseudolabel_dataset(
    dataset_root: Path,
    *,
    minimum_pseudolabel_count: int = 1,
    forbidden_input_roots: list[Path] | None = None,
    mapping_reference_overrides: list[Path] | None = None,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """逐项复验来源隔离、全部图片和几何置信数组。"""

    dataset_root = dataset_root.resolve()
    # NAS上的原始中间产物可能被外部权限任务变成不可读。覆盖副本只能按内容
    # SHA匹配登记来源，不能按文件名或调用顺序替换，以免错误参考被悄悄接受。
    override_by_sha: dict[str, dict[str, Any]] = {}
    for path in mapping_reference_overrides or []:
        fingerprint = _file_fingerprint(path)
        digest = str(fingerprint["sha256"])
        if digest in override_by_sha:
            raise RuntimeError(f"ReID伪标签参考覆盖副本SHA重复: {digest}")
        override_by_sha[digest] = fingerprint
    used_override_sha: set[str] = set()
    effective_reference_records: list[dict[str, Any]] = []
    summary = _json(dataset_root / "dataset_summary.json")
    if (
        summary.get("success") is not True
        or summary.get("manual_ground_truth") is not False
        or summary.get("label_source") != LABEL_SOURCE
    ):
        raise RuntimeError("ReID伪标签摘要未明确声明成功且非人工GT")
    animal_ids = [str(value) for value in summary.get("animal_ids", [])]
    if len(animal_ids) != 10 or len(set(animal_ids)) != 10:
        raise RuntimeError("ReID伪标签摘要没有10个唯一身份")
    image_size = int(summary["image_size"])
    minimum_margin = float(summary["minimum_mapping_margin_px"])
    manifest_path = Path(summary["manifest"]["path"]).resolve()
    manifest_rows = _rows(manifest_path)
    base_manifest = Path(summary["manifest"]["base_manifest"]["path"]).resolve()
    base_rows = _rows(base_manifest)
    base_validation = {
        (str(Path(row["path"]).resolve()), row["label"], row["split"])
        for row in base_rows
        if row["split"] == "val"
    }
    actual_validation = {
        (str(Path(row["path"]).resolve()), row["label"], row["split"])
        for row in manifest_rows
        if row["split"] == "val"
    }
    if actual_validation != base_validation:
        raise RuntimeError("ReID组合manifest的validation不再等于人工基础validation")
    pseudolabel_root = Path(
        summary.get("pseudolabel_root", dataset_root)
    ).resolve()
    pseudo_inventory = {
        path.resolve() for path in (pseudolabel_root / "train").glob("*/*.jpg")
    }
    pseudo_rows = [
        row
        for row in manifest_rows
        if Path(row["path"]).resolve() in pseudo_inventory
    ]
    if len(pseudo_rows) != len(pseudo_inventory) or len(pseudo_rows) < minimum_pseudolabel_count:
        raise RuntimeError(
            f"ReID伪标签manifest/磁盘清单不一致或数量不足: "
            f"rows={len(pseudo_rows)} files={len(pseudo_inventory)}"
        )
    if any(
        row["split"] != "train"
        or Path(row["path"]).resolve().parent.name != row["label"]
        for row in pseudo_rows
    ):
        raise RuntimeError("ReID伪标签图片的split/目录身份契约错误")
    resolved_paths = [Path(row["path"]).resolve() for row in manifest_rows]
    if len(set(resolved_paths)) != len(resolved_paths):
        raise RuntimeError("ReID组合manifest存在重复图片路径")
    image_metrics = []
    for index, (row, path) in enumerate(zip(manifest_rows, resolved_paths), start=1):
        expected_size = image_size if path in pseudo_inventory else None
        image_metrics.append(_decode_image(path, expected_size))
        if index % 5000 == 0:
            print(f"reid_pseudolabel_images_validated={index}/{len(manifest_rows)}", flush=True)
    expected_labels = set(animal_ids)
    counts = {
        split: Counter(
            row["label"] for row in manifest_rows if row["split"] == split
        )
        for split in ("train", "val")
    }
    if set(counts["train"]) != expected_labels or set(counts["val"]) != expected_labels:
        raise RuntimeError("ReID组合manifest的train/val身份覆盖不完整")

    sessions = list(summary.get("sessions", []))
    if len(sessions) != 5:
        raise RuntimeError("ReID伪标签必须有5个公开50cm社会会话")
    forbidden_roots = [Path(path).resolve() for path in (forbidden_input_roots or [])]
    for root in forbidden_roots:
        if not root.is_dir():
            raise RuntimeError(f"ReID禁止输入根目录不存在: {root}")
    for session in sessions:
        input_paths = [
            Path(value["path"]).resolve()
            for value in session.get("input_fingerprints", [])
        ]
        for path in input_paths:
            if any(path == root or root in path.parents for root in forbidden_roots):
                raise RuntimeError(
                    f"ReID伪标签错误使用了外部20cm评价输入: {path}"
                )
        diagnostics = Path(session["diagnostics"])
        with np.load(diagnostics) as payload:
            accepted = np.asarray(payload["accepted"], dtype=bool)
            margins = np.asarray(payload["mapping_margin_px"], dtype=np.float64)
            reference = np.asarray(
                payload["reference_mapping_matches"], dtype=bool
            )
        if accepted.shape != margins.shape or accepted.size != int(
            session["sampled_frame_count"]
        ):
            raise RuntimeError(f"ReID伪标签诊断数组形状错误: {session['name']}")
        if int(accepted.sum()) != int(session["accepted_frame_count"]):
            raise RuntimeError(f"ReID伪标签接受计数不一致: {session['name']}")
        if not np.isfinite(margins).all() or np.any(margins[accepted] < minimum_margin):
            raise RuntimeError(f"ReID伪标签包含低于margin门槛的接受帧: {session['name']}")
        reference_summary = session.get("reference_validation")
        if reference_summary is not None:
            reference_fingerprint = session.get("mapping_reference_fingerprint")
            if not isinstance(reference_fingerprint, dict):
                raise RuntimeError("ReID伪标签参考映射缺少来源指纹")
            reference_path = Path(reference_fingerprint.get("path", "")).resolve()
            expected_size = int(reference_fingerprint.get("size_bytes", -1))
            expected_sha = str(reference_fingerprint.get("sha256", ""))
            override = override_by_sha.get(expected_sha)
            if override is None:
                effective_fingerprint = _file_fingerprint(reference_path)
            else:
                effective_fingerprint = override
                used_override_sha.add(expected_sha)
            if int(effective_fingerprint["size_bytes"]) != expected_size:
                raise RuntimeError("ReID伪标签参考映射文件缺失或大小变化")
            if str(effective_fingerprint["sha256"]) != expected_sha:
                raise RuntimeError("ReID伪标签参考映射SHA-256变化")
            effective_reference_records.append(
                {
                    "registered_path": str(reference_path),
                    "effective_path": str(effective_fingerprint["path"]),
                    "size_bytes": expected_size,
                    "sha256": expected_sha,
                    "override_used": override is not None,
                }
            )
            accepted_reference = accepted[: reference.size]
            compared = reference[accepted_reference]
            if (
                compared.size != int(reference_summary["compared_accepted_frame_count"])
                or float(compared.mean()) != float(reference_summary["exact_mapping_accuracy"])
                or np.count_nonzero(~compared) != int(reference_summary["mismatch_count"])
            ):
                raise RuntimeError("ReID伪标签参考映射摘要无法由诊断数组重算")
        for path_text in session["visualizations"]:
            _decode_image(Path(path_text), None)
    unused_override_sha = set(override_by_sha) - used_override_sha
    if unused_override_sha:
        raise RuntimeError(
            "ReID伪标签参考覆盖副本未匹配任何登记SHA: "
            + ",".join(sorted(unused_override_sha))
        )
    validation_root = (
        output_dir.resolve()
        if output_dir is not None
        else dataset_root / "validation"
    )
    dashboard = validation_root / "reid_pseudolabel_validation.png"
    _dashboard(counts=counts, sessions=sessions, output=dashboard)
    result = {
        "success": True,
        "dataset_root": str(dataset_root),
        "pseudolabel_root": str(pseudolabel_root),
        "label_source": LABEL_SOURCE,
        "manual_ground_truth": False,
        "external_20cm_used": False,
        "forbidden_input_roots": [str(path) for path in forbidden_roots],
        "audited_session_input_count": sum(
            len(session.get("input_fingerprints", [])) for session in sessions
        ) + sum(
            session.get("mapping_reference_fingerprint") is not None
            for session in sessions
        ),
        "manifest_row_count": len(manifest_rows),
        "pseudolabel_count": len(pseudo_rows),
        "manual_validation_count": len(actual_validation),
        "class_counts": {
            split: dict(sorted(value.items())) for split, value in counts.items()
        },
        "decoded_image_count": len(image_metrics),
        "minimum_image_std": min(value["std"] for value in image_metrics),
        "session_count": len(sessions),
        "minimum_mapping_margin_px": minimum_margin,
        "mapping_reference_overrides": effective_reference_records,
        "validation_output_dir": str(validation_root),
        "dashboard": str(dashboard),
        "output_files": [str(dashboard)],
    }
    output = validation_root / "validation_summary.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, output)
    return result
