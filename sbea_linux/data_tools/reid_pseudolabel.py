"""从公开双鼠社会视频构建可审计的多视角ReID伪标签训练集。

实例序号在不同相机之间并不一致，因此本模块先用mask质心和相机标定求跨视角
几何匹配，只保留最优/次优重投影代价间隔足够大的帧。身份标签来自作者发布的
``corrpredid.csv``，必须明确记作伪标签，不能当作人工真值或外部测试标签。
"""

from __future__ import annotations

import csv
import itertools
import json
import os
import time
from pathlib import Path
from typing import Any, Sequence

import cv2
import matplotlib
import numpy as np
from pycocotools import mask as mask_util

from sbea_linux.calibration import MultiCameraCalibration, load_calibration
from sbea_linux.provenance import canonical_sha256, fingerprint_file
from sbea_linux.reid import create_multiview_crop, load_segmentations

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402


LABEL_SOURCE = "author_corrpredid_model_prediction_pseudolabel_not_manual_ground_truth"


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    os.replace(temporary, path)


def _valid_image(path: Path, image_size: int) -> bool:
    if not path.is_file() or path.stat().st_size == 0:
        return False
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    return (
        image is not None
        and image.shape[:2] == (image_size, image_size)
        and float(image.std()) > 1.0
    )


def _read_identity_csv(
    path: Path, *, animal_ids: Sequence[str], frame_count: int
) -> np.ndarray:
    """读取作者CSV并强制每帧都是当前两只动物的一一对应。"""

    with path.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.reader(handle))
    if not rows or rows[0] != [str(index) for index in range(len(animal_ids))]:
        raise RuntimeError(f"ReID伪标签CSV表头无效: {path}")
    values = np.asarray(rows[1:], dtype=object)
    if values.ndim != 2 or values.shape[1] != len(animal_ids) or values.shape[0] < frame_count:
        raise RuntimeError(
            f"ReID伪标签CSV形状{values.shape}不能覆盖"
            f"{frame_count}x{len(animal_ids)}个实际视频帧: {path}"
        )
    expected = set(map(str, animal_ids))
    for frame_index, row in enumerate(values):
        if set(map(str, row)) != expected:
            raise RuntimeError(
                f"ReID伪标签第{frame_index}帧不是身份一一对应: {row.tolist()}"
            )
    # 发布包中的社会视频是900帧节选，但corrpredid.csv保留27,000行完整记录；
    # 只消费实际可解码视频覆盖的前缀，同时仍验证整个CSV每行身份一一对应。
    return values[:frame_count]


def _mask_centroid(rle: dict[str, Any] | None) -> np.ndarray:
    if rle is None:
        raise RuntimeError("ReID伪标签匹配遇到空mask")
    mask = mask_util.decode(rle).astype(bool)
    rows, columns = np.nonzero(mask)
    if columns.size < 1:
        raise RuntimeError("ReID伪标签匹配遇到零面积mask")
    return np.asarray([columns.mean(), rows.mean()], dtype=np.float64)


def _triangulate(observations: np.ndarray, matrices: np.ndarray) -> np.ndarray:
    """用全部相机质心做线性DLT；退化齐次解会被明确拒绝。"""

    rows = np.empty((2 * len(observations), 4), dtype=np.float64)
    rows[0::2] = observations[:, 0, None] * matrices[:, 2] - matrices[:, 0]
    rows[1::2] = observations[:, 1, None] * matrices[:, 2] - matrices[:, 1]
    vector = np.linalg.svd(rows, full_matrices=False)[2][-1]
    if abs(vector[3]) < 1e-12:
        raise RuntimeError("ReID mask质心三角化得到退化齐次坐标")
    point = vector[:3] / vector[3]
    if not np.isfinite(point).all():
        raise RuntimeError("ReID mask质心三角化得到非有限坐标")
    return point


def two_animal_mapping_states(camera_count: int) -> np.ndarray:
    """固定相机0的两个track，枚举其余相机的2!排列。"""

    if camera_count < 2:
        raise ValueError("ReID几何匹配至少需要两个相机")
    permutations = list(itertools.permutations(range(2)))
    states = [
        np.asarray([(0, 1), *tail], dtype=np.int64)
        for tail in itertools.product(permutations, repeat=camera_count - 1)
    ]
    return np.stack(states)


def match_two_animal_centroids(
    centroids: np.ndarray,
    calibration: MultiCameraCalibration,
    states: np.ndarray | None = None,
) -> dict[str, Any]:
    """返回重投影误差最小的跨视角映射及与次优解的像素代价差。"""

    points = np.asarray(centroids, dtype=np.float64)
    expected = (calibration.camera_count, 2, 2)
    if points.shape != expected or not np.isfinite(points).all():
        raise ValueError(f"ReID mask质心形状{points.shape} != {expected}")
    candidates = two_animal_mapping_states(calibration.camera_count) if states is None else states
    costs = np.empty(len(candidates), dtype=np.float64)
    cameras = np.arange(calibration.camera_count)
    for state_index, state in enumerate(candidates):
        errors: list[float] = []
        for track_index in range(2):
            observations = points[cameras, state[:, track_index]]
            triangulation_observations = calibration.undistort_observations(
                observations[:, None, :]
            )[:, 0]
            point = _triangulate(
                triangulation_observations, calibration.projection
            )
            projected = np.stack(
                [
                    calibration.project_point(point, camera_index)
                    for camera_index in range(calibration.camera_count)
                ]
            )
            errors.extend(np.linalg.norm(observations - projected, axis=1))
        costs[state_index] = float(np.mean(errors))
    order = np.argsort(costs, kind="stable")
    best_index, second_index = map(int, order[:2])
    return {
        "mapping": candidates[best_index],
        "best_cost_px": float(costs[best_index]),
        "second_cost_px": float(costs[second_index]),
        "margin_px": float(costs[second_index] - costs[best_index]),
    }


def _session_visualizations(
    *,
    output_root: Path,
    session_name: str,
    frame_indices: np.ndarray,
    best_costs: np.ndarray,
    margins: np.ndarray,
    accepted: np.ndarray,
    minimum_margin: float,
    representative_crops: dict[str, list[Path]],
) -> list[Path]:
    """保存几何置信曲线和按身份抽样的真实四视角裁剪拼图。"""

    visual_root = output_root / "visualizations" / session_name
    visual_root.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(3, 1, figsize=(15, 9), constrained_layout=True)
    axes[0].plot(frame_indices, best_costs, linewidth=0.8, color="#2864a8")
    axes[0].set(title="Best centroid reprojection cost", ylabel="pixels")
    axes[1].plot(frame_indices, margins, linewidth=0.8, color="#2a7f62")
    axes[1].axhline(minimum_margin, color="#b33a3a", linestyle="--")
    axes[1].set(title="Best-to-second mapping margin", ylabel="pixels")
    axes[2].imshow(accepted[None, :], aspect="auto", cmap="RdYlGn", vmin=0, vmax=1)
    axes[2].set(title="Accepted high-confidence pseudo-label frames", xlabel="sampled frame")
    diagnostic = visual_root / "mapping_confidence.png"
    figure.savefig(diagnostic, dpi=170)
    plt.close(figure)

    tiles: list[np.ndarray] = []
    labels: list[str] = []
    for animal_id, paths in sorted(representative_crops.items()):
        if not paths:
            continue
        indices = np.unique(np.linspace(0, len(paths) - 1, min(4, len(paths)), dtype=int))
        for index in indices:
            image = cv2.imread(str(paths[int(index)]), cv2.IMREAD_COLOR)
            if image is None:
                raise RuntimeError(f"ReID伪标签拼图图片无法解码: {paths[int(index)]}")
            tiles.append(image)
            labels.append(f"{animal_id} | {paths[int(index)].stem}")
    if not tiles:
        raise RuntimeError(f"ReID伪标签会话没有可视化裁剪: {session_name}")
    columns = min(4, len(tiles))
    rows = []
    blank = np.zeros_like(tiles[0])
    for start in range(0, len(tiles), columns):
        row = []
        for image, label in zip(
            tiles[start : start + columns], labels[start : start + columns]
        ):
            tile = image.copy()
            cv2.rectangle(tile, (0, 0), (tile.shape[1], 25), (0, 0, 0), -1)
            cv2.putText(
                tile, label, (4, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.37,
                (255, 255, 255), 1, cv2.LINE_AA,
            )
            row.append(tile)
        row += [blank] * (columns - len(row))
        rows.append(np.concatenate(row, axis=1))
    montage = visual_root / "pseudolabel_crops.jpg"
    if not cv2.imwrite(str(montage), np.concatenate(rows, axis=0)):
        raise RuntimeError(f"ReID伪标签拼图写入失败: {montage}")
    for path in (diagnostic, montage):
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None or image.size == 0 or float(image.std()) <= 1:
            raise RuntimeError(f"ReID伪标签可视化为空或无法解码: {path}")
    return [diagnostic, montage]


def _build_session(
    *,
    session: dict[str, Any],
    output_root: Path,
    frame_stride: int,
    image_size: int,
    minimum_mapping_margin_px: float,
) -> dict[str, Any]:
    name = str(session["name"])
    animal_ids = [str(value) for value in session["animal_ids"]]
    if len(animal_ids) != 2 or len(set(animal_ids)) != 2:
        raise ValueError(f"社会视频ReID伪标签会话必须恰有两只动物: {name}")
    videos = [Path(value).resolve() for value in session["videos"]]
    segmentations = [Path(value).resolve() for value in session["segmentations"]]
    if len(videos) < 2 or len(videos) != len(segmentations):
        raise ValueError(f"ReID伪标签视频/mask相机数无效: {name}")
    calibration_path = Path(session["calibration"]).resolve()
    identity_csv = Path(session["identity_csv"]).resolve()
    camera_matrix_order = [int(value) for value in session["camera_matrix_order"]]
    if len(camera_matrix_order) != len(videos):
        raise ValueError(f"ReID伪标签标定顺序与相机数不一致: {name}")
    input_paths = [*videos, *segmentations, calibration_path, identity_csv]
    for path in input_paths:
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(path)
    masks = [load_segmentations(path) for path in segmentations]
    captures = [cv2.VideoCapture(str(path)) for path in videos]
    if not all(capture.isOpened() for capture in captures):
        raise RuntimeError(f"ReID伪标签会话视频无法全部打开: {name}")
    video_counts = [int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) for capture in captures]
    frame_count = min(*video_counts, *(len(value) for value in masks))
    configured_maximum = session.get("maximum_frames")
    if configured_maximum is not None:
        frame_count = min(frame_count, int(configured_maximum))
    identities = _read_identity_csv(
        identity_csv, animal_ids=animal_ids,
        frame_count=frame_count,
    )
    calibration = load_calibration(
        calibration_path,
        source_format=str(session.get("calibration_format", "matlab_sbea")),
        camera_order=camera_matrix_order,
        use_distortion=bool(session.get("use_distortion", False)),
    )
    states = two_animal_mapping_states(len(videos))
    reference_mapping = None
    reference_fingerprint = None
    reference_path_value = session.get("mapping_reference_npz")
    if reference_path_value is not None:
        reference_path = Path(reference_path_value).resolve()
        with np.load(reference_path) as payload:
            reference_mapping = np.asarray(payload["selected_mapping"], dtype=np.int64)
        reference_fingerprint = fingerprint_file(reference_path)
        if reference_mapping.ndim != 3 or reference_mapping.shape[1:] != (
            len(videos), 2
        ):
            raise RuntimeError(f"ReID伪标签参考映射形状无效: {reference_mapping.shape}")

    sampled_indices: list[int] = []
    best_costs: list[float] = []
    margins: list[float] = []
    accepted_values: list[bool] = []
    reference_matches: list[bool] = []
    representative: dict[str, list[Path]] = {animal: [] for animal in animal_ids}
    written = resumed = rejected = 0
    for frame_index in range(frame_count):
        if frame_index % frame_stride:
            if not all(capture.grab() for capture in captures):
                raise RuntimeError(f"ReID伪标签跳帧失败: {name} frame={frame_index}")
            continue
        decoded = [capture.read() for capture in captures]
        if not all(ok and frame is not None for ok, frame in decoded):
            raise RuntimeError(f"ReID伪标签视频解码失败: {name} frame={frame_index}")
        frames = [frame for _, frame in decoded]
        centroids = np.stack(
            [
                [_mask_centroid(masks[camera][frame_index][instance]) for instance in range(2)]
                for camera in range(len(videos))
            ]
        )
        match = match_two_animal_centroids(centroids, calibration, states)
        mapping = np.asarray(match["mapping"], dtype=np.int64)
        accepted = float(match["margin_px"]) >= minimum_mapping_margin_px
        sampled_indices.append(frame_index)
        best_costs.append(float(match["best_cost_px"]))
        margins.append(float(match["margin_px"]))
        accepted_values.append(accepted)
        if reference_mapping is not None and frame_index < len(reference_mapping):
            reference_matches.append(bool(np.array_equal(mapping, reference_mapping[frame_index])))
        if not accepted:
            rejected += 1
            continue
        for track_index in range(2):
            animal_id = str(identities[frame_index, track_index])
            track_rles = [
                [masks[camera][frame_index][int(mapping[camera, track_index])]]
                for camera in range(len(videos))
            ]
            target = (
                output_root / "train" / animal_id /
                f"{name}_frame-{frame_index:06d}_track-{track_index}.jpg"
            )
            target.parent.mkdir(parents=True, exist_ok=True)
            if _valid_image(target, image_size):
                resumed += 1
            else:
                crop = create_multiview_crop(
                    frames, track_rles, (image_size, image_size)
                )
                temporary = target.with_name(target.stem + ".part.jpg")
                if not cv2.imwrite(str(temporary), crop):
                    raise RuntimeError(f"ReID伪标签裁剪写入失败: {temporary}")
                os.replace(temporary, target)
                if not _valid_image(target, image_size):
                    raise RuntimeError(f"ReID伪标签裁剪无效: {target}")
                written += 1
            representative[animal_id].append(target)
        if len(sampled_indices) % 500 == 0:
            print(
                f"session={name} sampled={len(sampled_indices)} "
                f"accepted={sum(accepted_values)} rejected={rejected}",
                flush=True,
            )
    for capture in captures:
        capture.release()
    sampled = np.asarray(sampled_indices, dtype=np.int64)
    best = np.asarray(best_costs, dtype=np.float64)
    margin = np.asarray(margins, dtype=np.float64)
    accepted_array = np.asarray(accepted_values, dtype=bool)
    diagnostics_path = output_root / "diagnostics" / f"{name}.npz"
    diagnostics_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        diagnostics_path,
        frame_indices=sampled,
        best_cost_px=best,
        mapping_margin_px=margin,
        accepted=accepted_array,
        reference_mapping_matches=np.asarray(reference_matches, dtype=bool),
    )
    visuals = _session_visualizations(
        output_root=output_root,
        session_name=name,
        frame_indices=sampled,
        best_costs=best,
        margins=margin,
        accepted=accepted_array,
        minimum_margin=minimum_mapping_margin_px,
        representative_crops=representative,
    )
    reference_summary = None
    if reference_mapping is not None:
        reference_values = np.asarray(reference_matches, dtype=bool)
        accepted_reference = accepted_array[: len(reference_values)]
        compared = reference_values[accepted_reference]
        if compared.size < 1:
            raise RuntimeError("ReID伪标签参考区间没有高置信帧")
        reference_summary = {
            "compared_accepted_frame_count": int(compared.size),
            "exact_mapping_accuracy": float(compared.mean()),
            "mismatch_count": int(np.count_nonzero(~compared)),
        }
        minimum_reference_accuracy = float(
            session.get("minimum_reference_mapping_accuracy", 0.999)
        )
        if reference_summary["exact_mapping_accuracy"] < minimum_reference_accuracy:
            raise RuntimeError(
                f"ReID伪标签几何映射参考精度未达标: {reference_summary}"
            )
    return {
        "name": name,
        "animal_ids": animal_ids,
        "frame_count": frame_count,
        "sampled_frame_count": int(len(sampled)),
        "accepted_frame_count": int(accepted_array.sum()),
        "rejected_ambiguous_frame_count": int((~accepted_array).sum()),
        "acceptance_fraction": float(accepted_array.mean()),
        "crop_count": int(2 * accepted_array.sum()),
        "written_crop_count": written,
        "resumed_crop_count": resumed,
        "best_cost_px": {
            "mean": float(best.mean()),
            "p95": float(np.percentile(best, 95)),
            "maximum": float(best.max()),
        },
        "mapping_margin_px": {
            "minimum_accepted": float(margin[accepted_array].min()),
            "median": float(np.median(margin)),
        },
        "reference_validation": reference_summary,
        "mapping_reference_fingerprint": reference_fingerprint,
        "diagnostics": str(diagnostics_path),
        "visualizations": [str(path) for path in visuals],
        "input_fingerprints": [fingerprint_file(path) for path in input_paths],
    }


def _combined_manifest(
    *, output_root: Path, base_manifest: Path, animal_ids: Sequence[str]
) -> dict[str, Any]:
    """合并伪标签train与人工train/val；val永远不读取社会视频。"""

    with base_manifest.open(newline="", encoding="utf-8") as handle:
        base_rows = list(csv.DictReader(handle))
    if not base_rows or set(base_rows[0]) != {"path", "label", "split"}:
        raise RuntimeError(f"ReID基础manifest列无效: {base_manifest}")
    expected = set(map(str, animal_ids))
    if any(row["split"] not in {"train", "val"} for row in base_rows):
        raise RuntimeError("ReID基础manifest只能含人工train/val")
    for split in ("train", "val"):
        present = {row["label"] for row in base_rows if row["split"] == split}
        if present != expected:
            raise RuntimeError(f"ReID基础manifest的{split}身份不完整: {sorted(present)}")
    pseudo_rows = [
        {"path": str(path.resolve()), "label": path.parent.name, "split": "train"}
        for path in sorted((output_root / "train").glob("*/*.jpg"))
    ]
    if {row["label"] for row in pseudo_rows} != expected:
        raise RuntimeError("ReID伪标签训练裁剪没有覆盖全部身份")
    rows = [*base_rows, *pseudo_rows]
    paths = [Path(row["path"]).resolve() for row in rows]
    if len(set(paths)) != len(paths) or any(not path.is_file() for path in paths):
        raise RuntimeError("ReID组合manifest存在重复或缺失图片")
    manifest = output_root / "manifest.csv"
    with manifest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["path", "label", "split"])
        writer.writeheader()
        writer.writerows(rows)
    return {
        "path": str(manifest),
        "base_manifest": fingerprint_file(base_manifest),
        "base_train_count": sum(row["split"] == "train" for row in base_rows),
        "manual_validation_count": sum(row["split"] == "val" for row in base_rows),
        "pseudolabel_train_count": len(pseudo_rows),
        "total_train_count": sum(row["split"] == "train" for row in rows),
        "total_validation_count": sum(row["split"] == "val" for row in rows),
        "validation_label_source": "published_single_mouse_session_identity_manual_by_design",
        "external_20cm_used": False,
    }


def build_reid_pseudolabel_dataset(plan: dict[str, Any], output_root: Path) -> dict[str, Any]:
    """执行计划并生成断点可恢复的数据、图像诊断、manifest和来源摘要。"""

    started = time.time()
    if plan.get("schema_version") != 1:
        raise ValueError("Unsupported ReID pseudolabel plan schema")
    if plan.get("label_source") != LABEL_SOURCE:
        raise ValueError("ReID pseudolabel plan must explicitly declare non-GT label source")
    animal_ids = [str(value) for value in plan["animal_ids"]]
    if len(animal_ids) != 10 or len(set(animal_ids)) != 10:
        raise ValueError("公开ReID伪标签消融必须明确覆盖10个唯一身份")
    frame_stride = int(plan.get("frame_stride", 4))
    image_size = int(plan.get("image_size", 224))
    minimum_margin = float(plan.get("minimum_mapping_margin_px", 20.0))
    if frame_stride < 1 or image_size < 32 or minimum_margin <= 0:
        raise ValueError("ReID pseudolabel stride/image_size/margin parameters are invalid")
    sessions = list(plan.get("sessions", []))
    if not sessions:
        raise ValueError("ReID pseudolabel plan has no sessions")
    covered = [str(animal) for session in sessions for animal in session["animal_ids"]]
    if set(covered) != set(animal_ids) or len(covered) != len(animal_ids):
        raise ValueError("ReID pseudolabel sessions must cover every identity exactly once")
    output_root = output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    contract = {
        "plan": plan,
        "output_root": str(output_root),
    }
    contract_sha256 = canonical_sha256(contract)
    summary_path = output_root / "dataset_summary.json"
    if summary_path.is_file():
        previous = json.loads(summary_path.read_text(encoding="utf-8"))
        if previous.get("contract_sha256") != contract_sha256:
            raise RuntimeError("Refusing to reuse changed ReID pseudolabel dataset")
        if previous.get("success") is True:
            manifest = Path(previous["manifest"]["path"])
            if manifest.is_file() and manifest.stat().st_size > 0:
                return previous
    _atomic_json(
        summary_path,
        {
            "success": False,
            "contract_sha256": contract_sha256,
            "label_source": LABEL_SOURCE,
            "failure_note": "伪标签数据未完成，不能用于训练",
        },
    )
    session_summaries = [
        _build_session(
            session=dict(session),
            output_root=output_root,
            frame_stride=frame_stride,
            image_size=image_size,
            minimum_mapping_margin_px=minimum_margin,
        )
        for session in sessions
    ]
    manifest = _combined_manifest(
        output_root=output_root,
        base_manifest=Path(plan["base_manifest"]).resolve(),
        animal_ids=animal_ids,
    )
    summary = {
        "success": True,
        "contract_sha256": contract_sha256,
        "label_source": LABEL_SOURCE,
        "manual_ground_truth": False,
        "scientific_scope": "weak-supervision ablation; never replace manual validation labels",
        "animal_ids": animal_ids,
        "session_count": len(session_summaries),
        "frame_stride": frame_stride,
        "image_size": image_size,
        "minimum_mapping_margin_px": minimum_margin,
        "sampled_frame_count": sum(item["sampled_frame_count"] for item in session_summaries),
        "accepted_frame_count": sum(item["accepted_frame_count"] for item in session_summaries),
        "crop_count": sum(item["crop_count"] for item in session_summaries),
        "sessions": session_summaries,
        "manifest": manifest,
        "elapsed_seconds": time.time() - started,
        "output_files": [
            str(Path(manifest["path"])),
            *[
                visual
                for session in session_summaries
                for visual in session["visualizations"]
            ],
        ],
    }
    _atomic_json(summary_path, summary)
    return summary


def assemble_reid_pseudolabel_manifest(
    *,
    pseudolabel_root: Path,
    base_manifest: Path,
    output_root: Path,
    mapping_reference_npz: Path | None = None,
) -> dict[str, Any]:
    """用新的人工train/val重新组装已生成的伪标签，不复制或改写裁剪图片。"""

    pseudolabel_root = pseudolabel_root.resolve()
    base_manifest = base_manifest.resolve()
    output_root = output_root.resolve()
    source_summary_path = pseudolabel_root / "dataset_summary.json"
    source = json.loads(source_summary_path.read_text(encoding="utf-8"))
    if (
        source.get("success") is not True
        or source.get("label_source") != LABEL_SOURCE
        or source.get("manual_ground_truth") is not False
    ):
        raise RuntimeError("源ReID伪标签数据没有通过生成契约")
    animal_ids = [str(value) for value in source["animal_ids"]]
    with base_manifest.open(newline="", encoding="utf-8") as handle:
        base_rows = list(csv.DictReader(handle))
    if not base_rows or set(base_rows[0]) != {"path", "label", "split"}:
        raise RuntimeError("重组ReID基础manifest列无效")
    for split in ("train", "val"):
        labels = {row["label"] for row in base_rows if row["split"] == split}
        if labels != set(animal_ids):
            raise RuntimeError(f"重组ReID基础manifest的{split}身份不完整")
    pseudo_rows = [
        {"path": str(path.resolve()), "label": path.parent.name, "split": "train"}
        for path in sorted((pseudolabel_root / "train").glob("*/*.jpg"))
    ]
    if len(pseudo_rows) != int(source["crop_count"]):
        raise RuntimeError("重组ReID伪标签磁盘数量与源摘要不一致")
    rows = [*base_rows, *pseudo_rows]
    paths = [Path(row["path"]).resolve() for row in rows]
    if len(set(paths)) != len(paths) or any(not path.is_file() for path in paths):
        raise RuntimeError("重组ReID manifest存在重复或缺失路径")
    output_root.mkdir(parents=True, exist_ok=True)
    manifest = output_root / "manifest.csv"
    with manifest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["path", "label", "split"])
        writer.writeheader()
        writer.writerows(rows)
    assembled = dict(source)
    assembled_sessions = [dict(value) for value in source["sessions"]]
    if mapping_reference_npz is not None:
        reference_entries = [
            value for value in assembled_sessions
            if value.get("reference_validation") is not None
        ]
        if len(reference_entries) != 1:
            raise RuntimeError("重组ReID数据无法唯一定位参考映射会话")
        reference_entries[0]["mapping_reference_fingerprint"] = fingerprint_file(
            mapping_reference_npz.resolve()
        )
    assembled.update(
        {
            "success": True,
            "sessions": assembled_sessions,
            "pseudolabel_root": str(pseudolabel_root),
            "pseudolabel_generation_summary": fingerprint_file(source_summary_path),
            "assembly_contract_sha256": canonical_sha256(
                {
                    "pseudolabel_generation_summary": fingerprint_file(
                        source_summary_path
                    ),
                    "base_manifest": fingerprint_file(base_manifest),
                }
            ),
            "manifest": {
                "path": str(manifest),
                "base_manifest": fingerprint_file(base_manifest),
                "base_train_count": sum(row["split"] == "train" for row in base_rows),
                "manual_validation_count": sum(
                    row["split"] == "val" for row in base_rows
                ),
                "pseudolabel_train_count": len(pseudo_rows),
                "total_train_count": sum(row["split"] == "train" for row in rows),
                "total_validation_count": sum(row["split"] == "val" for row in rows),
                "validation_label_source": (
                    "rebuilt_public_single_mouse_50cm_temporal_holdout"
                ),
                "external_20cm_used": False,
            },
            "output_files": [str(manifest), *source.get("output_files", [])[1:]],
        }
    )
    _atomic_json(output_root / "dataset_summary.json", assembled)
    return assembled
