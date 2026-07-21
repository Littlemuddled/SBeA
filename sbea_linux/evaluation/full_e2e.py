"""公开全量训练到行为图谱的最终结构审计和效果汇总。"""

from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import matplotlib
import numpy as np
from pycocotools import mask as mask_util
from scipy.io import loadmat

from sbea_linux.config import ConfigurationError
from sbea_linux.behavior.cluster_io import read_cluster_timeline
from sbea_linux.config_tools import verify_selected_provenance

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402


TRAINING_STAGE_DIRS = {
    "yolact_pseudo": "yolact_pseudo",
    "yolact_dataset": "yolact_dataset",
    "yolact_train": "yolact_model",
    "coca_dataset": "coca_dataset",
    "vistr_train": "vistr_model",
    "reid_dataset": "reid_dataset",
    "reid_manifest": "reid_manifest",
    "reid_train": "reid_model",
    "dlc_dataset": "dlc_project",
    "dlc_train": "dlc_model",
}


def _json(path: Path) -> dict[str, Any]:
    if not path.is_file() or path.stat().st_size == 0:
        raise RuntimeError(f"Missing or empty JSON: {path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise RuntimeError(f"JSON root is not a mapping: {path}")
    return value


def _load_resource_summary(output_root: Path, *, required: bool) -> dict[str, Any] | None:
    """读取资源监控摘要；正式选模链必须有明确成功状态。"""

    resource_path = output_root / "monitoring" / "resource_summary.json"
    if not resource_path.is_file():
        if required:
            raise RuntimeError(f"Missing selected full E2E resource summary: {resource_path}")
        return None
    resources = _json(resource_path)
    if required and resources.get("success") is not True:
        raise RuntimeError("Selected full E2E resource summary is not successful")
    return resources


def _file(path: Path) -> Path:
    if not path.is_file() or path.stat().st_size == 0:
        raise RuntimeError(f"Missing or empty output: {path}")
    return path


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(4 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _provenance_file(entry: dict[str, Any], *, name: str) -> Path:
    """按物化时记录的大小和SHA-256复核外部长训证据。"""

    if not isinstance(entry, dict):
        raise RuntimeError(f"Selected-model provenance entry is not a mapping: {name}")
    path = _file(Path(str(entry.get("path", ""))).resolve())
    expected_size = int(entry.get("size_bytes", -1))
    expected_digest = str(entry.get("sha256", ""))
    if path.stat().st_size != expected_size:
        raise RuntimeError(
            f"Selected-model provenance size changed: {name}: "
            f"{path.stat().st_size} != {expected_size}"
        )
    actual_digest = _sha256(path)
    if actual_digest != expected_digest:
        raise RuntimeError(
            f"Selected-model provenance SHA-256 changed: {name}: "
            f"{actual_digest} != {expected_digest}"
        )
    return path


def _selected_sources(raw: dict[str, Any], config: Path) -> dict[str, Any] | None:
    """读取独立长训选优清单；旧的单目录任务没有该字段时保持向后兼容。"""
    try:
        return verify_selected_provenance(raw_config=raw, config_path=config)
    except ConfigurationError as error:
        raise RuntimeError(f"Selected-model provenance validation failed: {error}") from error


def _rle_area(value: dict[str, Any]) -> float:
    rle = dict(value)
    if isinstance(rle.get("counts"), str):
        rle["counts"] = rle["counts"].encode("ascii")
    return float(mask_util.area(rle))


def _audit_segmentation(
    root: Path,
    cameras: list[dict[str, Any]],
    frame_count: int,
    animal_count: int,
    *,
    require_raw: bool = True,
) -> dict[str, Any]:
    areas: list[float] = []
    files = []
    for camera in cameras:
        directory = root / str(camera["name"])
        suffixes = ("rawresult", "correctedresult") if require_raw else ("correctedresult",)
        for suffix in suffixes:
            matches = list(directory.glob(f"*-{suffix}.json"))
            if len(matches) != 1:
                raise RuntimeError(f"Expected one {suffix} for {camera['name']}: {matches}")
            payload = _json(matches[0])
            frames = payload.get("annotations", [{}])[0].get("segmentations")
            if int(payload.get("frame_count", -1)) != frame_count or len(frames or []) != frame_count:
                raise RuntimeError(f"Segmentation frame count mismatch: {matches[0]}")
            for frame in frames:
                if not isinstance(frame, list) or len(frame) != animal_count:
                    raise RuntimeError(f"Segmentation instance count mismatch: {matches[0]}")
                for rle in frame:
                    area = _rle_area(rle)
                    if area <= 0:
                        raise RuntimeError(f"Empty instance mask: {matches[0]}")
                    areas.append(area)
            files.append(str(matches[0]))
    return {
        "file_count": len(files),
        "mask_count": len(areas),
        "mask_area_mean": float(np.mean(areas)),
        "mask_area_minimum": float(np.min(areas)),
        "files": files,
    }


def _audit_pose(
    root: Path,
    cameras: list[dict[str, Any]],
    expected_shape: tuple[int, int, int, int],
) -> dict[str, Any]:
    score_values: list[np.ndarray] = []
    coordinate_values: list[np.ndarray] = []
    for camera in cameras:
        path = _file(root / str(camera["name"]) / "dlc_video_poses.npz")
        with np.load(path, allow_pickle=True) as payload:
            keypoints = np.asarray(payload["keypoints"], dtype=np.float64)
        if keypoints.shape != expected_shape:
            raise RuntimeError(f"Pose shape {keypoints.shape} != {expected_shape}: {path}")
        coordinate_values.append(keypoints[..., :2])
        score_values.append(keypoints[..., 2])
    coordinates = np.concatenate([value.reshape(-1) for value in coordinate_values])
    scores = np.concatenate([value.reshape(-1) for value in score_values])
    if not np.isfinite(scores).all() or np.count_nonzero(np.isfinite(coordinates)) == 0:
        raise RuntimeError("Pose output has invalid scores or no finite coordinates")
    return {
        "shape_per_camera": list(expected_shape),
        "finite_coordinate_fraction": float(np.isfinite(coordinates).mean()),
        "score_mean": float(scores.mean()),
        "score_minimum": float(scores.min()),
    }


def _mat_coords(path: Path) -> np.ndarray:
    payload = loadmat(_file(path))
    if "coords3d" not in payload:
        raise RuntimeError(f"MAT lacks coords3d: {path}")
    return np.asarray(payload["coords3d"], dtype=np.float64)


def _matlab_string(value: Any) -> str:
    """把MATLAB char/cell中的单个身份名规范化为Python字符串。"""

    if isinstance(value, bytes):
        return value.decode("utf-8")
    array = np.asarray(value)
    if array.dtype == object:
        if array.size != 1:
            raise RuntimeError(f"MAT identity cell element is not scalar: {array.shape}")
        return _matlab_string(array.reshape(-1)[0])
    if array.dtype.kind in {"U", "S"}:
        return "".join(str(item) for item in array.reshape(-1))
    return str(value)


def _mat_identity_names(path: Path) -> list[str]:
    """读取MAT中的name3d，兼容cell数组和字符矩阵两种SciPy表示。"""

    payload = loadmat(_file(path))
    if "name3d" not in payload:
        raise RuntimeError(f"MAT lacks name3d: {path}")
    raw = np.asarray(payload["name3d"])
    if raw.dtype.kind in {"U", "S"} and raw.ndim == 2 and raw.shape[0] > 1:
        return ["".join(str(item) for item in row.reshape(-1)) for row in raw]
    return [_matlab_string(item) for item in raw.reshape(-1)]


def _compare_mat(
    path: Path, values: np.ndarray, *, expected_names: list[str] | None = None
) -> float:
    actual = _mat_coords(path)
    expected = values.reshape(values.shape[0], -1)
    if actual.shape != expected.shape:
        raise RuntimeError(f"MAT shape {actual.shape} != {expected.shape}: {path}")
    actual_finite = np.isfinite(actual)
    expected_finite = np.isfinite(expected)
    if not np.array_equal(actual_finite, expected_finite):
        raise RuntimeError(f"MAT/NPZ non-finite positions differ: {path}")
    if not actual_finite.any():
        raise RuntimeError(f"MAT/NPZ comparison has no finite entries: {path}")
    maximum = float(np.max(np.abs(actual[actual_finite] - expected[actual_finite])))
    if maximum != 0.0:
        raise RuntimeError(f"MAT/NPZ coordinate values differ: {path} max={maximum}")
    if expected_names is not None:
        actual_names = _mat_identity_names(path)
        if actual_names != [str(value) for value in expected_names]:
            raise RuntimeError(
                f"MAT identity names differ: {path}: {actual_names} != {expected_names}"
            )
    return maximum


def _stage_root(output_root: Path, stage: str) -> Path:
    if stage in TRAINING_STAGE_DIRS:
        return output_root / "training" / TRAINING_STAGE_DIRS[stage]
    return output_root / "stages" / stage


def _audit_stage_contracts(output_root: Path, stages: list[str]) -> dict[str, Any]:
    manifests = []
    declared_visuals = []
    for stage in stages:
        root = _stage_root(output_root, stage)
        status = _json(root / "status.json")
        if status.get("success") is not True:
            raise RuntimeError(f"Stage status is not successful: {stage}")
        manifest = _json(root / "visualizations" / "visualization_manifest.json")
        if manifest.get("success") is not True:
            raise RuntimeError(f"Stage visualization is not successful: {stage}")
        declared = manifest.get("files", manifest.get("output_files", []))
        if not isinstance(declared, list) or not declared:
            raise RuntimeError(f"Stage visualization declares no files: {stage}")
        root_resolved = root.resolve()
        for value in declared:
            if not isinstance(value, str) or not value.strip():
                raise RuntimeError(f"Stage visualization path is invalid: {stage}: {value!r}")
            declared_path = (root_resolved / value).resolve()
            if declared_path != root_resolved and root_resolved not in declared_path.parents:
                raise RuntimeError(
                    f"Stage visualization escapes stage root: {stage}: {value}"
                )
            if declared_path.suffix.lower() not in {
                ".png", ".jpg", ".jpeg", ".mp4", ".avi"
            }:
                raise RuntimeError(
                    f"Stage visualization is not an image/video: {stage}: {value}"
                )
            declared_visuals.append(str(_file(declared_path)))
        manifests.append(str(root / "visualizations" / "visualization_manifest.json"))
    return {
        "stage_count": len(stages),
        "visualization_manifest_count": len(manifests),
        "declared_visual_file_count": len(declared_visuals),
    }


def _identity_csv_values(
    path: Path,
    *,
    frame_count: int,
    animal_count: int,
) -> np.ndarray:
    """解析身份CSV并验证完整表格，不能仅凭非空或行数放行。"""

    with _file(path).open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.reader(handle))
    expected_header = [str(index) for index in range(animal_count)]
    if not rows or rows[0] != expected_header:
        raise RuntimeError(f"Identity CSV header mismatch: {path}")
    values = np.asarray(rows[1:], dtype=str)
    if values.shape != (frame_count, animal_count):
        raise RuntimeError(f"Identity CSV shape mismatch: {path}: {values.shape}")
    return values


def _decode_visuals(paths: list[Path]) -> dict[str, int]:
    """实际解码每张图和每个视频的首/中/末帧，拒绝空白常量媒体。"""

    image_count = video_count = decoded_video_frames = 0
    for path in paths:
        suffix = path.suffix.lower()
        if suffix in {".png", ".jpg", ".jpeg"}:
            image = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if image is None or min(image.shape[:2]) < 2 or float(image.std()) < 1e-3:
                raise RuntimeError(f"Visual image is undecodable or constant: {path}")
            image_count += 1
            continue
        capture = cv2.VideoCapture(str(path))
        if not capture.isOpened():
            raise RuntimeError(f"Cannot open visual video: {path}")
        count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        positions = sorted({0, max(count // 2, 0), max(count - 1, 0)}) if count > 0 else [0]
        decoded = 0
        for position in positions:
            capture.set(cv2.CAP_PROP_POS_FRAMES, position)
            ok, frame = capture.read()
            if ok and frame is not None and min(frame.shape[:2]) >= 2 and float(frame.std()) >= 1e-3:
                decoded += 1
        capture.release()
        if decoded != len(positions):
            raise RuntimeError(
                f"Visual video did not decode all sampled frames: {path} ({decoded}/{len(positions)})"
            )
        video_count += 1
        decoded_video_frames += decoded
    return {
        "image_count": image_count,
        "video_count": video_count,
        "sampled_video_frame_count": decoded_video_frames,
    }


def _read_transition_edges(path: Path) -> Counter[tuple[int, int]]:
    """读取聚合转换边，拒绝重复自环、非正计数和错误表头。"""

    with _file(path).open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        expected_fields = ["source_cluster", "target_cluster", "transition_count"]
        if reader.fieldnames != expected_fields:
            raise RuntimeError(f"Behavior transition edge fields mismatch: {path}")
        rows = list(reader)
    edges: Counter[tuple[int, int]] = Counter()
    for row in rows:
        edge = (int(row["source_cluster"]), int(row["target_cluster"]))
        count = int(row["transition_count"])
        if edge[0] == edge[1] or count <= 0 or edge in edges:
            raise RuntimeError(f"Behavior transition edge is invalid: {path}: {row}")
        edges[edge] = count
    return edges


def _audit_behavior_map(
    root: Path, *, frame_count: int
) -> tuple[dict[str, Any], np.ndarray]:
    """交叉核对DTAK矩阵、模块时间轴、聚类和转换边。"""

    behavior = _json(root / "behavior_summary.json")
    if int(behavior.get("frame_count", -1)) != frame_count:
        raise RuntimeError("Behavior summary frame count mismatch")
    module_count = int(behavior.get("module_count", -1))
    if module_count < 1:
        raise RuntimeError("Behavior map has no modules")

    similarity = np.load(_file(root / "dtak_similarity.npy"))
    if similarity.shape != (module_count, module_count):
        raise RuntimeError(
            f"DTAK matrix shape {similarity.shape} != {(module_count, module_count)}"
        )
    if not np.isfinite(similarity).all():
        raise RuntimeError("DTAK similarity matrix is non-finite")
    if float(similarity.min()) < -1e-8 or float(similarity.max()) > 1.0 + 1e-8:
        raise RuntimeError("DTAK similarity is outside [0, 1]")
    if not np.allclose(similarity, similarity.T, atol=1e-10, rtol=0.0):
        raise RuntimeError("DTAK similarity matrix is not symmetric")
    if float(np.max(np.abs(np.diag(similarity) - 1))) > 1e-8:
        raise RuntimeError("DTAK similarity diagonal is not one")

    frame_embedding = np.load(_file(root / "frame_embedding.npy"))
    module_embedding = np.load(_file(root / "module_embedding.npy"))
    if frame_embedding.shape[0] != frame_count or frame_embedding.ndim != 2:
        raise RuntimeError("Frame UMAP embedding shape mismatch")
    if module_embedding.shape != (module_count, 2):
        raise RuntimeError("Module UMAP embedding shape mismatch")
    if not np.isfinite(frame_embedding).all() or not np.isfinite(module_embedding).all():
        raise RuntimeError("Behavior UMAP embedding is non-finite")

    timeline = read_cluster_timeline(root / "clusters.csv")
    if len(timeline["module_labels"]) != module_count or int(timeline["ends"][-1]) != frame_count:
        raise RuntimeError("Behavior clusters do not cover the declared modules/frames")
    labels = np.asarray(timeline["module_labels"], dtype=np.int64)
    cluster_ids = sorted(set(int(value) for value in labels))
    cluster_count = int(behavior.get("cluster_count", -1))
    if cluster_count != len(cluster_ids) or cluster_count < 1:
        raise RuntimeError("Behavior cluster count does not match clusters.csv")
    cluster_sizes = {
        str(label): int(np.count_nonzero(labels == label)) for label in cluster_ids
    }
    if behavior.get("cluster_sizes") != cluster_sizes:
        raise RuntimeError("Behavior cluster sizes do not match clusters.csv")
    lengths = timeline["ends"] - timeline["starts"]
    if int(behavior.get("module_length_min", -1)) != int(lengths.min()):
        raise RuntimeError("Behavior module_length_min mismatch")
    if int(behavior.get("module_length_max", -1)) != int(lengths.max()):
        raise RuntimeError("Behavior module_length_max mismatch")

    with (root / "clusters.csv").open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    expected_fields = [
        "module", "start_frame", "end_frame", "embedding_x", "embedding_y", "cluster"
    ]
    if not rows or list(rows[0]) != expected_fields or len(rows) != module_count:
        raise RuntimeError("Behavior clusters.csv fields or row count mismatch")
    for index, row in enumerate(rows):
        if int(row["module"]) != index:
            raise RuntimeError("Behavior module numbering is not contiguous")
        if not np.isclose(float(row["embedding_x"]), module_embedding[index, 0]):
            raise RuntimeError("Behavior cluster embedding_x differs from module_embedding.npy")
        if not np.isclose(float(row["embedding_y"]), module_embedding[index, 1]):
            raise RuntimeError("Behavior cluster embedding_y differs from module_embedding.npy")

    expected_edges = Counter(
        (int(left), int(right))
        for left, right in zip(labels[:-1], labels[1:])
        if left != right
    )
    actual_edges = _read_transition_edges(root / "transition_edges.csv")
    if actual_edges != expected_edges:
        raise RuntimeError("Behavior transition edges differ from cluster timeline")
    if int(behavior.get("transition_edge_count", -1)) != len(actual_edges):
        raise RuntimeError("Behavior transition edge count mismatch")
    if int(behavior.get("nan_count", -1)) != 0:
        raise RuntimeError("Behavior summary reports nonzero NaN count")
    return behavior, similarity


def _audit_behavior_consensus(
    root: Path,
    *,
    frame_count: int,
    expected_seeds: list[int],
) -> dict[str, Any]:
    """核对多seed共指派矩阵、标签时间轴和图谱，拒绝普通DTW替代。"""

    summary = _json(root / "behavior_consensus_summary.json")
    if summary.get("success") is not True or summary.get("quality_passed") is not True:
        raise RuntimeError("Behavior consensus quality gate did not pass")
    if summary.get("dtak_replaced_by_dtw") is not False:
        raise RuntimeError("Behavior consensus does not prove official DTAK semantics")
    if summary.get("method") != (
        "official_single_seed_DTAK_UMAP_density_watershed_coassignment_consensus"
    ):
        raise RuntimeError("Behavior consensus method mismatch")
    if int(summary.get("frame_count", -1)) != frame_count:
        raise RuntimeError("Behavior consensus frame count mismatch")
    if summary.get("input_seeds") != expected_seeds:
        raise RuntimeError("Behavior consensus seed list differs from configuration")
    if int(summary.get("input_seed_count", -1)) != len(expected_seeds):
        raise RuntimeError("Behavior consensus seed count mismatch")
    module_count = int(summary.get("module_count", -1))
    if module_count < 1:
        raise RuntimeError("Behavior consensus has no modules")

    coassignment = np.load(_file(root / "consensus_coassignment.npy"))
    if coassignment.shape != (module_count, module_count):
        raise RuntimeError("Behavior consensus coassignment shape mismatch")
    if not np.isfinite(coassignment).all():
        raise RuntimeError("Behavior consensus coassignment is non-finite")
    if float(coassignment.min()) < -1e-8 or float(coassignment.max()) > 1.0 + 1e-8:
        raise RuntimeError("Behavior consensus coassignment is outside [0, 1]")
    if not np.allclose(coassignment, coassignment.T, atol=1e-10, rtol=0.0):
        raise RuntimeError("Behavior consensus coassignment is not symmetric")
    if float(np.max(np.abs(np.diag(coassignment) - 1))) > 1e-8:
        raise RuntimeError("Behavior consensus coassignment diagonal is not one")

    embedding = np.load(_file(root / "consensus_embedding.npy"))
    if embedding.shape != (module_count, 2) or not np.isfinite(embedding).all():
        raise RuntimeError("Behavior consensus embedding shape/value mismatch")
    with np.load(_file(root / "consensus_labels.npz")) as labels:
        module_labels = np.asarray(labels["module_labels"], dtype=np.int64)
        frame_labels = np.asarray(labels["frame_labels"], dtype=np.int64)
        starts = np.asarray(labels["starts"], dtype=np.int64)
        ends = np.asarray(labels["ends"], dtype=np.int64)
    if module_labels.shape != (module_count,) or frame_labels.shape != (frame_count,):
        raise RuntimeError("Behavior consensus label shape mismatch")
    if starts.shape != (module_count,) or ends.shape != (module_count,):
        raise RuntimeError("Behavior consensus boundary shape mismatch")

    timeline = read_cluster_timeline(root / "clusters.csv")
    if not np.array_equal(timeline["module_labels"], module_labels):
        raise RuntimeError("Behavior consensus CSV/NPZ module labels differ")
    if not np.array_equal(timeline["frame_labels"], frame_labels):
        raise RuntimeError("Behavior consensus CSV/NPZ frame labels differ")
    if not np.array_equal(timeline["starts"], starts) or not np.array_equal(
        timeline["ends"], ends
    ):
        raise RuntimeError("Behavior consensus CSV/NPZ boundaries differ")
    if int(ends[-1]) != frame_count:
        raise RuntimeError("Behavior consensus modules do not cover all frames")

    cluster_ids = sorted(set(int(value) for value in module_labels))
    cluster_count = int(summary.get("consensus_cluster_count", -1))
    if cluster_count != len(cluster_ids) or cluster_count < 1:
        raise RuntimeError("Behavior consensus cluster count mismatch")
    cluster_sizes = {
        str(label): int(np.count_nonzero(module_labels == label))
        for label in cluster_ids
    }
    if summary.get("cluster_sizes") != cluster_sizes:
        raise RuntimeError("Behavior consensus cluster sizes mismatch")
    expected_edges = Counter(
        (int(left), int(right))
        for left, right in zip(module_labels[:-1], module_labels[1:])
        if left != right
    )
    actual_edges = _read_transition_edges(root / "transition_edges.csv")
    if actual_edges != expected_edges:
        raise RuntimeError("Behavior consensus transition edges differ from labels")
    if int(summary.get("transition_edge_count", -1)) != len(actual_edges):
        raise RuntimeError("Behavior consensus transition edge count mismatch")
    return summary


def _dashboard(metrics: dict[str, float], quality_passed: bool, output: Path) -> None:
    names = list(metrics)
    values = [metrics[name] for name in names]
    figure = plt.figure(figsize=(14, 8), constrained_layout=True)
    grid = figure.add_gridspec(2, 1, height_ratios=[1, 2.2])
    title = figure.add_subplot(grid[0])
    title.axis("off")
    title.text(0.0, 0.82, "SBeA public full-data end-to-end effect report", fontsize=22, weight="bold")
    title.text(
        0.0,
        0.44,
        "Structural audit: PASS    Quality thresholds: " + ("PASS" if quality_passed else "NOT MET"),
        fontsize=15,
        color="#19733b" if quality_passed else "#a13b2b",
    )
    title.text(
        0.0,
        0.12,
        "Metrics are reported as measured; low values are not converted into success.",
        fontsize=11,
        color="#555555",
    )
    axis = figure.add_subplot(grid[1])
    y = np.arange(len(names))
    axis.barh(y, values, color="#4c78a8")
    axis.set_yticks(y, names)
    axis.invert_yaxis()
    axis.grid(axis="x", alpha=0.25)
    for index, value in enumerate(values):
        axis.text(value, index, f"  {value:.4g}", va="center", fontsize=10)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=180)
    plt.close(figure)


def audit_full_e2e(*, config: Path, output_root: Path) -> dict[str, Any]:
    """拒绝缺失、空结果、形状错误和非有限核心数组，并汇总真实效果。"""

    import yaml

    raw = yaml.safe_load(config.read_text(encoding="utf-8"))
    inputs = raw.get("inputs", {})
    external_mode = bool(
        isinstance(inputs, dict)
        and (inputs.get("segmentation_root") or inputs.get("pose_root"))
    )
    selected_sources = _selected_sources(raw, config)
    stages = [str(value) for value in raw["pipeline"]["stages"]]
    cameras = list(raw["dataset"]["cameras"])
    frame_count = int(raw["dataset"]["frame_stop"]) - int(raw["dataset"].get("frame_start", 0))
    animal_count = int(raw["dataset"]["animal_count"])
    keypoint_count = len(raw["pose"]["keypoints"])
    stem = str(raw["dataset"]["output_stem"])
    stage_contracts = _audit_stage_contracts(output_root, stages)
    segmentation_root = (
        Path(str(inputs["segmentation_root"])).expanduser().resolve()
        if external_mode and inputs.get("segmentation_root")
        else output_root / "stages" / "segmentation"
    )
    pose_root = (
        Path(str(inputs["pose_root"])).expanduser().resolve()
        if external_mode and inputs.get("pose_root")
        else output_root / "stages" / "pose2d"
    )
    segmentation = _audit_segmentation(
        segmentation_root,
        cameras,
        frame_count,
        animal_count,
        require_raw=not external_mode,
    )
    pose = _audit_pose(
        pose_root,
        cameras,
        (frame_count, animal_count, keypoint_count, 3),
    )

    reconstruction_root = output_root / "stages" / "reconstruction"
    with np.load(_file(reconstruction_root / f"{stem}-reconstruction.npz"), allow_pickle=True) as data:
        raw3d = np.asarray(data["raw_coords3d"], dtype=np.float64)
        rot3d = np.asarray(data["rotated_coords3d"], dtype=np.float64)
        provisional3d = np.asarray(data["identity_coords3d"], dtype=np.float64)
    expected_3d = (frame_count, animal_count, keypoint_count, 3)
    if any(value.shape != expected_3d for value in (raw3d, rot3d, provisional3d)):
        raise RuntimeError("Reconstruction coordinate shape mismatch")
    if any(not np.isfinite(value).all() for value in (raw3d, rot3d, provisional3d)):
        raise RuntimeError("Reconstruction coordinates contain NaN or infinity")
    finite_fraction = float(np.isfinite(rot3d).mean())
    if finite_fraction <= 0:
        raise RuntimeError("3D reconstruction has no finite coordinate")
    mat_errors = {
        "raw3d": _compare_mat(reconstruction_root / f"{stem}-raw3d.mat", raw3d),
        "rot3d": _compare_mat(reconstruction_root / f"{stem}-rot3d.mat", rot3d),
        "provisional_id3d": _compare_mat(
            reconstruction_root / f"{stem}-id3d.mat",
            provisional3d,
            expected_names=[str(value) for value in raw["dataset"]["animal_ids"]],
        ),
    }
    reconstruction_summary = _json(reconstruction_root / f"{stem}-reconstruction-summary.json")

    identity_root = output_root / "stages" / "identity"
    with np.load(_file(identity_root / "identity_predictions.npz"), allow_pickle=True) as data:
        identity3d = np.asarray(data["identity_coords3d"], dtype=np.float64)
        raw_ids = np.asarray(data["raw_ids"], dtype=str)
        restricted_ids = np.asarray(data["restricted_independent_ids"], dtype=str)
        corrected_ids = np.asarray(data["corrected_ids"], dtype=str)
    if identity3d.shape != expected_3d or not np.isfinite(identity3d).all():
        raise RuntimeError("Final identity 3D output has wrong shape or non-finite coordinates")
    expected_id_shape = (frame_count, animal_count)
    if any(
        value.shape != expected_id_shape
        for value in (raw_ids, restricted_ids, corrected_ids)
    ):
        raise RuntimeError("Identity label arrays have wrong shape")
    expected_ids = set(map(str, raw["dataset"]["animal_ids"]))
    if any(set(map(str, row)) != expected_ids for row in corrected_ids):
        raise RuntimeError("Corrected identities are not one-to-one in every frame")
    mat_errors["model_id3d"] = _compare_mat(
        identity_root / f"{stem}-model-id3d.mat",
        identity3d,
        expected_names=[str(value) for value in raw["dataset"]["animal_ids"]],
    )
    mat_errors["standard_identity_id3d"] = _compare_mat(
        identity_root / f"{stem}-id3d.mat",
        identity3d,
        expected_names=[str(value) for value in raw["dataset"]["animal_ids"]],
    )
    prefixed_identity_csvs = (
        f"{stem}-model-predid.csv",
        f"{stem}-model-corrpredid.csv",
    )
    expected_csv_values = {
        "predid.csv": restricted_ids,
        "corrpredid.csv": corrected_ids,
        "allclass-predid.csv": raw_ids,
        prefixed_identity_csvs[0]: restricted_ids,
        prefixed_identity_csvs[1]: corrected_ids,
    }
    csv_values = {
        name: _identity_csv_values(
            identity_root / name,
            frame_count=frame_count,
            animal_count=animal_count,
        )
        for name in expected_csv_values
    }
    for name, expected_values in expected_csv_values.items():
        if not np.array_equal(csv_values[name], expected_values):
            raise RuntimeError(f"Identity CSV differs from NPZ labels: {name}")
    csv_row_counts = {name: frame_count + 1 for name in csv_values}
    identity_summary = _json(identity_root / "identity_summary.json")
    quality = _json(output_root / "stages" / "quality_report" / "quality_report.json")

    behavior_root = output_root / "stages" / "behavior_map"
    behavior, similarity = _audit_behavior_map(
        behavior_root, frame_count=frame_count
    )
    for name in ("clusters.csv", "transition_edges.csv", "behavior_atlas.png", "behavior_graph.png"):
        _file(behavior_root / name)

    consensus = None
    if "behavior_consensus" in stages:
        consensus_root = output_root / "stages" / "behavior_consensus"
        consensus_parameters = raw.get("behavior", {}).get("consensus", {})
        configured_seeds = consensus_parameters.get("seeds")
        if not isinstance(configured_seeds, list) or not configured_seeds:
            raise RuntimeError("Behavior consensus configuration has no seeds")
        consensus = _audit_behavior_consensus(
            consensus_root,
            frame_count=frame_count,
            expected_seeds=[int(value) for value in configured_seeds],
        )
        for name in (
            "clusters.csv",
            "transition_edges.csv",
            "behavior_consensus_overview.png",
            "behavior_consensus_graph.png",
        ):
            _file(consensus_root / name)

    if external_mode:
        # 外部输入模式只审计本次实际运行的下游链，不把作者中间产物伪装成本轮训练结果。
        evaluations = {}
        training = {}
        provenance_visual_files: list[Path] = []
    elif selected_sources is None:
        # 旧版统一目录仍可审计；新正式任务走下面的外部长训来源清单，二者不可混用。
        evaluations = {
            name: _json(output_root / "evaluation" / name / "evaluation_summary.json")
            for name in (
                "yolact_valid",
                "yolact_test",
                "vistr_valid",
                "vistr_test",
                "reid_cross_session",
                "dlc_public_pose",
            )
        }
        training = {
            "yolact": _json(output_root / "training" / "yolact_model" / "training_summary.json"),
            "vistr": _json(output_root / "training" / "vistr_model" / "training_summary.json"),
            "reid": _json(output_root / "training" / "reid_model" / "training_summary.json"),
            "dlc": _json(output_root / "training" / "dlc_model" / "training_summary.json"),
        }
        provenance_visual_files: list[Path] = []
    else:
        # 每个路径都先校验物化时记录的大小和SHA；因此外部目录被覆盖后不能沿用旧报告。
        evaluations = {
            "yolact_valid": _json(_provenance_file(
                selected_sources["yolact_reproduction_branch"]["valid_evaluation"],
                name="yolact.valid_evaluation",
            )),
            "yolact_test": _json(_provenance_file(
                selected_sources["yolact_reproduction_branch"]["test_evaluation"],
                name="yolact.test_evaluation",
            )),
            "vistr_valid": _json(_provenance_file(
                selected_sources["segmentation"]["valid_evaluation"],
                name="vistr.valid_evaluation",
            )),
            "vistr_test": _json(_provenance_file(
                selected_sources["segmentation"]["test_evaluation"],
                name="vistr.test_evaluation",
            )),
            "reid_cross_session": _json(_provenance_file(
                selected_sources["identity"]["validation_evaluation"],
                name="reid.validation_evaluation",
            )),
            "dlc_public_pose": _json(_provenance_file(
                selected_sources["pose"]["external_holdout_evaluation"],
                name="dlc.external_holdout_evaluation",
            )),
        }
        training = {
            "yolact": _json(_provenance_file(
                selected_sources["yolact_reproduction_branch"]["training_summary"],
                name="yolact.training_summary",
            )),
            "vistr": _json(_provenance_file(
                selected_sources["segmentation"]["training_summary"],
                name="vistr.training_summary",
            )),
            "reid": _json(_provenance_file(
                selected_sources["identity"]["training_summary"],
                name="reid.training_summary",
            )),
            "dlc": _json(_provenance_file(
                selected_sources["pose"]["training_summary"],
                name="dlc.training_summary",
            )),
        }
        provenance_visual_files = []
        for section in (
            "yolact_reproduction_branch", "segmentation", "pose", "identity"
        ):
            visual_entries = selected_sources[section].get("visuals")
            if not isinstance(visual_entries, list) or not visual_entries:
                raise RuntimeError(f"Selected-model provenance has no visuals: {section}")
            for index, entry in enumerate(visual_entries):
                provenance_visual_files.append(
                    _provenance_file(entry, name=f"{section}.visuals[{index}]")
                )
    if training and any(value.get("success") is not True for value in training.values()):
        raise RuntimeError("At least one selected model training summary is incomplete")
    if evaluations and any(value.get("success") is not True for value in evaluations.values()):
        # DLC相机留出报告使用evaluation_completed字段；其质量门禁已在物化前单独通过。
        non_dlc_failed = any(
            value.get("success") is not True
            for name, value in evaluations.items()
            if name != "dlc_public_pose"
        )
        dlc_failed = evaluations["dlc_public_pose"].get("evaluation_completed") is not True
        if non_dlc_failed or dlc_failed:
            raise RuntimeError("At least one independent model evaluation failed")
    resources = _load_resource_summary(
        output_root,
        required=selected_sources is not None or external_mode,
    )
    visual_files = [
        path
        for path in output_root.rglob("*")
        if path.is_file() and path.suffix.lower() in {".png", ".jpg", ".jpeg", ".mp4", ".avi"}
    ]
    # 独立长训的选优曲线、对比拼图、混淆门禁图也属于最终人可读证据集。
    visual_files.extend(provenance_visual_files)
    visual_files = list(dict.fromkeys(path.resolve() for path in visual_files))
    if not visual_files or any(path.stat().st_size == 0 for path in visual_files):
        raise RuntimeError("Visual output set is empty or contains empty files")
    visual_decode = _decode_visuals(visual_files)

    dlc_payload = evaluations.get("dlc_public_pose")
    if dlc_payload is None:
        dlc_error = None
    elif "latest_metrics" in dlc_payload:
        dlc_error = float(dlc_payload["latest_metrics"]["Test error(px)"])
    else:
        dlc_error = float(dlc_payload["metrics"]["mean_error_px"])
    reid_protocol = (
        selected_sources.get("identity", {}).get("selection_protocol")
        if selected_sources is not None
        else None
    )
    reid_metric_name = (
        "ReID same-domain validation top1"
        if reid_protocol
        == "author_released_50cm_same_domain_validation_operational_baseline"
        else "ReID cross-session top1"
    )
    model_metrics: dict[str, float] = {}
    if not external_mode:
        model_metrics.update({
            "YOLACT valid AP50:95": float(evaluations["yolact_valid"]["coco_segmentation"]["AP_50_95"]),
            "YOLACT test AP50:95": float(evaluations["yolact_test"]["coco_segmentation"]["AP_50_95"]),
            "VisTR valid matched IoU": float(evaluations["vistr_valid"]["mean_matched_iou"]),
            "VisTR test matched IoU": float(evaluations["vistr_test"]["mean_matched_iou"]),
            reid_metric_name: float(evaluations["reid_cross_session"]["top1_accuracy"]),
        })
        if dlc_error is not None:
            model_metrics["DLC external holdout mean error px"] = dlc_error
    model_metrics.update({
        "3D mean reprojection px": float(quality["reprojection_error_pixels"]["mean"]),
        "3D p95 reprojection px": float(quality["reprojection_error_pixels"]["p95"]),
        "Final 3D NaN fraction": float(1 - np.isfinite(identity3d).mean()),
        "Identity switch frames": float(len(quality.get("identity_switch_frames", []))),
        "Behavior modules": float(behavior["module_count"]),
        "Behavior clusters": float(behavior["cluster_count"]),
    })
    if consensus is not None:
        model_metrics.update(
            {
                "Behavior consensus clusters": float(consensus["consensus_cluster_count"]),
                "Behavior consensus mean member ARI": float(consensus["mean_member_frame_ari"]),
                "Behavior consensus minimum leave-one-out ARI": float(
                    consensus["minimum_leave_one_seed_out_consensus_ari"]
                ),
            }
        )
    quality_failures = list(quality.get("failures", []))
    dashboard = output_root / "FINAL_EFFECT_DASHBOARD.png"
    _dashboard(model_metrics, not quality_failures, dashboard)
    dashboard_decode = _decode_visuals([dashboard])
    visual_decode["image_count"] += dashboard_decode["image_count"]
    result = {
        "success": True,
        "meaning_of_success": "all required files, shapes, finite-value checks, stage contracts and independent evaluations completed",
        "quality_thresholds_passed": not quality_failures,
        "quality_failures": quality_failures,
        "public_data_scope": "official public full training splits plus public rec11 900-frame four-view inference record",
        "external_input_mode": external_mode,
        "external_input_roots": {
            "segmentation_root": str(segmentation_root),
            "pose_root": str(pose_root),
        } if external_mode else None,
        "public_pose_label_note": "published DLC reference/prediction CSV is used because the original manually labeled DLC project was not released",
        "selected_model_provenance": (
            raw.get("selected_model_provenance") if selected_sources is not None else None
        ),
        "frame_count": frame_count,
        "camera_count": len(cameras),
        "animal_count": animal_count,
        "keypoint_count": keypoint_count,
        "stage_contracts": stage_contracts,
        "training_initialization": {
            name: value.get("initialization_mode", value.get("checkpoint_mode"))
            for name, value in training.items()
        },
        "training_resources": {
            name: {
                "elapsed_seconds": value.get("elapsed_seconds"),
                "peak_gpu_memory_bytes": value.get("peak_gpu_memory_bytes"),
            }
            for name, value in training.items()
        },
        "end_to_end_resource_monitor": resources,
        "segmentation": segmentation,
        "pose2d": pose,
        "reconstruction": {
            "finite_fraction": finite_fraction,
            "mean_reprojection_error_pixels": reconstruction_summary.get("mean_reprojection_error_pixels"),
            "mat_npz_maximum_absolute_errors": mat_errors,
        },
        "identity": {
            "csv_row_counts": csv_row_counts,
            "corrected_assignment_switch_frames": identity_summary.get("corrected_assignment_switch_frames"),
            "gpu": identity_summary.get("gpu"),
        },
        "behavior": {
            "dtak_shape": list(similarity.shape),
            "cluster_count": behavior["cluster_count"],
            "module_count": behavior["module_count"],
            "transition_edge_count": behavior["transition_edge_count"],
            "consensus": (
                None
                if consensus is None
                else {
                    "input_seeds": consensus["input_seeds"],
                    "cluster_count": consensus["consensus_cluster_count"],
                    "mean_member_frame_ari": consensus["mean_member_frame_ari"],
                    "minimum_leave_one_seed_out_consensus_ari": consensus[
                        "minimum_leave_one_seed_out_consensus_ari"
                    ],
                }
            ),
        },
        "model_metrics": model_metrics,
        "visual_file_count": len(visual_files) + 1,
        "visual_decode": visual_decode,
        "dashboard": str(dashboard),
    }
    report = output_root / "FINAL_EFFECT_REPORT.json"
    report.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    markdown = [
        "# SBeA 公开全量端到端效果报告",
        "",
        f"- 结构验收：通过",
        f"- 质量阈值：{'通过' if not quality_failures else '未全部达到'}",
        f"- 帧/相机/动物/关键点：{frame_count}/{len(cameras)}/{animal_count}/{keypoint_count}",
        f"- 人可读图片或视频：{len(visual_files) + 1}",
        "",
        "| 指标 | 实测值 |",
        "|---|---:|",
        *[f"| {name} | {value:.6g} |" for name, value in model_metrics.items()],
        "",
        "结构验收只表示产物真实存在、可解码、形状正确且核心数值有效；指标未达阈值时会在 JSON 中原样列出，不会被标记为效果通过。",
    ]
    (output_root / "FINAL_EFFECT_REPORT.md").write_text("\n".join(markdown) + "\n", encoding="utf-8")
    return result
