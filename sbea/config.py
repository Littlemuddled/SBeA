"""流水线 YAML 配置加载、路径解析和严格字段验证。"""

from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

import yaml


class ConfigurationError(ValueError):
    pass


def _is_absolute_path(path: Path) -> bool:
    """接受当前系统绝对路径；Windows 上也允许只做结构校验的 Linux 路径。"""

    text = str(path)
    return path.is_absolute() or (
        os.name == "nt"
        and (
            PurePosixPath(text).is_absolute()
            or text.startswith(("/", "\\"))
        )
    )


def _validate_initialization_choice(
    *,
    context: str,
    initial: Any,
    resume: Any,
    from_scratch: bool,
    from_scratch_key: str,
) -> str:
    """校验训练初始化来源，避免把已有任务权重误报成“从头训练”。

    三种模式必须且只能选择一种：任务权重微调、训练断点恢复，或显式的
    任务级从头训练。返回值用于后续校验对应文件并写入可审计摘要。
    """
    selected = int(bool(initial)) + int(bool(resume)) + int(bool(from_scratch))
    if selected != 1:
        raise ConfigurationError(
            f"{context} requires exactly one of initial checkpoint, resume checkpoint, "
            f"or {from_scratch_key}=true"
        )
    if from_scratch:
        return "from_scratch"
    return "initial_checkpoint" if initial else "resume_checkpoint"


def _required(mapping: dict[str, Any], key: str, context: str) -> Any:
    if key not in mapping:
        raise ConfigurationError(f"Missing {context}.{key}")
    return mapping[key]


def _reject_unknown_keys(
    mapping: dict[str, Any], allowed: set[str], context: str
) -> None:
    unknown = sorted(set(mapping) - allowed)
    if unknown:
        raise ConfigurationError(
            f"Unknown {context} keys: {', '.join(unknown)}"
        )


def _producer_precedes_consumer(stages: list[str], producer: str, consumer: str) -> bool:
    """只有同一流水线中明确位于消费者之前的训练阶段才能声明未来模型。"""

    return (
        producer in stages
        and consumer in stages
        and stages.index(producer) < stages.index(consumer)
    )


_SAFE_REID_NAME = re.compile(r"^[A-Za-z0-9_.-]+$")


def _validate_reid_sessions(
    *,
    reid_training: dict[str, Any],
    camera_order: list[str],
    animal_ids: list[str],
    configured_stage_order: list[str],
    output_dir: Path,
    check_inputs: bool,
) -> list[dict[str, Any]]:
    """校验显式ReID会话，禁止连续视频被悄悄按帧拆进不同split。"""

    sessions = reid_training.get("sessions", [])
    if sessions is None:
        sessions = []
    if not isinstance(sessions, list):
        raise ConfigurationError("training.reid.sessions must be a list")
    if "reid_dataset" in configured_stage_order and not sessions:
        raise ConfigurationError("reid_dataset stage requires training.reid.sessions")
    if (
        "reid_dataset" in configured_stage_order
        and "reid_manifest" in configured_stage_order
        and not _producer_precedes_consumer(
            configured_stage_order, "reid_dataset", "reid_manifest"
        )
    ):
        raise ConfigurationError(
            "reid_dataset must precede reid_manifest in pipeline.stages"
        )

    default_image_size = int(reid_training.get("image_size", 224))
    default_frame_stride = int(reid_training.get("frame_stride", 1))
    default_maximum_frames = reid_training.get("maximum_frames")
    if default_image_size < 32:
        raise ConfigurationError("training.reid.image_size must be at least 32")
    if default_frame_stride < 1:
        raise ConfigurationError("training.reid.frame_stride must be positive")
    if default_maximum_frames is not None and int(default_maximum_frames) < 1:
        raise ConfigurationError(
            "training.reid.maximum_frames must be positive or null"
        )

    names: set[str] = set()
    used_paths: dict[Path, str] = {}
    split_animals: dict[str, set[str]] = {
        "train": set(), "val": set(), "test": set()
    }
    allowed_session_keys = {
        "name", "animal_id", "split", "cameras",
        "image_size", "frame_stride", "maximum_frames",
    }
    allowed_camera_keys = {
        "video", "segmentation_json", "video_start_frame",
        "segmentation_start_index",
    }
    for index, session in enumerate(sessions):
        context = f"training.reid.sessions[{index}]"
        if not isinstance(session, dict):
            raise ConfigurationError(f"{context} must be a mapping")
        _reject_unknown_keys(session, allowed_session_keys, context)
        name = str(_required(session, "name", context))
        animal_id = str(_required(session, "animal_id", context))
        split = str(_required(session, "split", context))
        if _SAFE_REID_NAME.fullmatch(name) is None or name in names:
            raise ConfigurationError(
                f"{context}.name must be a unique filesystem-safe name"
            )
        names.add(name)
        if animal_id not in animal_ids or _SAFE_REID_NAME.fullmatch(animal_id) is None:
            raise ConfigurationError(f"{context}.animal_id is unknown or unsafe: {animal_id}")
        if split not in split_animals:
            raise ConfigurationError(f"{context}.split must be train, val, or test")
        split_animals[split].add(animal_id)
        session_image_size = int(session.get("image_size", default_image_size))
        session_frame_stride = int(session.get("frame_stride", default_frame_stride))
        session_maximum_frames = session.get(
            "maximum_frames", default_maximum_frames
        )
        if session_image_size < 32:
            raise ConfigurationError(f"{context}.image_size must be at least 32")
        if session_frame_stride < 1:
            raise ConfigurationError(f"{context}.frame_stride must be positive")
        if session_maximum_frames is not None and int(session_maximum_frames) < 1:
            raise ConfigurationError(
                f"{context}.maximum_frames must be positive or null"
            )

        cameras = _required(session, "cameras", context)
        if not isinstance(cameras, dict) or set(map(str, cameras)) != set(camera_order):
            raise ConfigurationError(
                f"{context}.cameras must exactly match configured cameras {camera_order}"
            )
        for camera_name in camera_order:
            camera_context = f"{context}.cameras.{camera_name}"
            camera = cameras[camera_name]
            if not isinstance(camera, dict):
                raise ConfigurationError(f"{camera_context} must be a mapping")
            _reject_unknown_keys(camera, allowed_camera_keys, camera_context)
            for key in ("video", "segmentation_json"):
                path = Path(_required(camera, key, camera_context))
                if not _is_absolute_path(path):
                    raise ConfigurationError(f"{camera_context}.{key} must be absolute")
                resolved = path.resolve()
                previous = used_paths.get(resolved)
                if previous is not None:
                    raise ConfigurationError(
                        f"ReID input path is reused by {previous} and {camera_context}.{key}: "
                        f"{resolved}"
                    )
                used_paths[resolved] = f"{camera_context}.{key}"
                if check_inputs and not resolved.is_file():
                    raise ConfigurationError(
                        f"ReID session input does not exist: {resolved}"
                    )
            for key in ("video_start_frame", "segmentation_start_index"):
                if int(camera.get(key, 0)) < 0:
                    raise ConfigurationError(f"{camera_context}.{key} must be non-negative")

    if sessions:
        required_animals = set(animal_ids)
        for split in ("train", "val"):
            missing = sorted(required_animals - split_animals[split])
            if missing:
                raise ConfigurationError(
                    f"training.reid.sessions missing {split} animals: {missing}"
                )
        if split_animals["test"]:
            missing = sorted(required_animals - split_animals["test"])
            if missing:
                raise ConfigurationError(
                    f"training.reid.sessions missing test animals: {missing}"
                )
        generated_root = output_dir / "training" / "reid_dataset"
        if (
            check_inputs
            and "reid_manifest" in configured_stage_order
            and "reid_dataset" not in configured_stage_order
            and not generated_root.is_dir()
        ):
            raise ConfigurationError(
                f"ReID generated dataset does not exist: {generated_root}; "
                "run reid_dataset first"
            )
    return sessions


def _is_declared_future_model(
    *,
    stage: str,
    path: Path,
    raw: dict[str, Any],
    output_dir: Path,
) -> bool:
    """精确识别本次任务前序训练阶段将产生的模型路径。

    这不是通用的“跳过存在性检查”：仅允许三个固定生产者、固定消费者和固定输出
    契约。视频、标定、外部数据、初始权重及任意其他缺失路径仍按原规则拒绝。
    """

    stages = [str(value) for value in raw.get("pipeline", {}).get("stages", [])]
    if stage == "segmentation" and _producer_precedes_consumer(
        stages, "vistr_train", "segmentation"
    ):
        return path == output_dir / "training" / "vistr_model" / "checkpoint.pth"
    if stage == "identity" and _producer_precedes_consumer(
        stages, "reid_train", "identity"
    ):
        return path == output_dir / "training" / "reid_model" / "best_model_state.pt"
    if stage == "pose" and _producer_precedes_consumer(
        stages, "dlc_train", "pose2d"
    ):
        dlc = raw.get("training", {}).get("dlc", {})
        project_config = dlc.get("project_config")
        if not project_config:
            return False
        project_root = Path(project_config).parent
        expected_name = f"snapshot-{int(dlc.get('max_iterations', -1))}"
        return (
            path.name == expected_name
            and project_root in path.parents
            and "dlc-models" in path.parts
            and path.parent.name == "train"
        )
    return False


@dataclass(frozen=True)
class PipelineConfig:
    path: Path
    raw: dict[str, Any]

    @property
    def output_dir(self) -> Path:
        return Path(self.raw["project"]["output_dir"])

    @property
    def cameras(self) -> list[dict[str, Any]]:
        return self.raw["dataset"]["cameras"]

    @property
    def keypoints(self) -> list[str]:
        return self.raw["pose"]["keypoints"]


def load_config(
    path: Path,
    check_inputs: bool = True,
    configured_stages_override: list[str] | None = None,
) -> PipelineConfig:
    path = path.expanduser().resolve()
    if not path.is_file():
        raise ConfigurationError(f"Config does not exist: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ConfigurationError("Config root must be a mapping")
    if raw.get("schema_version") != 1:
        raise ConfigurationError(f"Unsupported schema_version: {raw.get('schema_version')!r}")
    configured_stage_order = [
        str(value)
        for value in (
            configured_stages_override
            if configured_stages_override is not None
            else raw.get("pipeline", {}).get("stages", [])
        )
    ]
    configured_stages = set(configured_stage_order)

    project = _required(raw, "project", "config")
    dataset = _required(raw, "dataset", "config")
    pose = _required(raw, "pose", "config")
    calibration = _required(raw, "calibration", "config")
    models = _required(raw, "models", "config")
    for name, value in (("project", project), ("dataset", dataset), ("pose", pose),
                        ("calibration", calibration), ("models", models)):
        if not isinstance(value, dict):
            raise ConfigurationError(f"config.{name} must be a mapping")

    output_dir = Path(_required(project, "output_dir", "project"))
    cache_dir = Path(_required(project, "cache_dir", "project"))
    if not _is_absolute_path(output_dir) or not _is_absolute_path(cache_dir):
        raise ConfigurationError("project output_dir and cache_dir must be absolute paths")

    # 可视化是工程验收契约的一部分，而不是运行结束后可有可无的脚本。
    # required=true 时禁止关闭 enabled，避免配置表面通过但没有任何人可读产物。
    visualization = raw.get("visualization", {})
    if not isinstance(visualization, dict):
        raise ConfigurationError("config.visualization must be a mapping")
    _reject_unknown_keys(
        visualization,
        {
            "enabled",
            "required",
            "max_video_frames",
            "video_fps",
            "sample_count",
            "draw_low_confidence",
        },
        "visualization",
    )
    visualization_enabled = bool(visualization.get("enabled", True))
    visualization_required = bool(visualization.get("required", True))
    if visualization_required and not visualization_enabled:
        raise ConfigurationError(
            "visualization.required=true requires visualization.enabled=true"
        )
    if int(visualization.get("max_video_frames", 300)) < 1:
        raise ConfigurationError("visualization.max_video_frames must be positive")
    if float(visualization.get("video_fps", 30.0)) <= 0:
        raise ConfigurationError("visualization.video_fps must be positive")
    if int(visualization.get("sample_count", 12)) < 1:
        raise ConfigurationError("visualization.sample_count must be positive")

    external_inputs = raw.get("inputs", {})
    if not isinstance(external_inputs, dict):
        raise ConfigurationError("config.inputs must be a mapping")
    for key in ("segmentation_root", "pose_root"):
        value = external_inputs.get(key)
        if value is not None:
            input_path = Path(value)
            if not _is_absolute_path(input_path):
                raise ConfigurationError(f"inputs.{key} must be an absolute path")
            if check_inputs and not input_path.is_dir():
                raise ConfigurationError(f"inputs.{key} does not exist: {input_path}")
    external_reconstruction = external_inputs.get("reconstruction_npz")
    if external_reconstruction is not None:
        reconstruction_path = Path(external_reconstruction)
        if not _is_absolute_path(reconstruction_path):
            raise ConfigurationError("inputs.reconstruction_npz must be an absolute path")
        if check_inputs and (
            not reconstruction_path.is_file() or reconstruction_path.stat().st_size == 0
        ):
            raise ConfigurationError(
                f"inputs.reconstruction_npz is missing or empty: {reconstruction_path}"
            )

    fps = float(_required(dataset, "fps", "dataset"))
    if fps <= 0:
        raise ConfigurationError("dataset.fps must be positive")
    if float(dataset.get("fps_tolerance", 0.05)) < 0:
        raise ConfigurationError("dataset.fps_tolerance must be non-negative")
    frame_start = int(dataset.get("frame_start", 0))
    frame_stop = dataset.get("frame_stop")
    if frame_start < 0:
        raise ConfigurationError("dataset.frame_start must be non-negative")
    if frame_stop is not None and int(frame_stop) <= frame_start:
        raise ConfigurationError("dataset.frame_stop must be greater than frame_start")
    animal_count = int(_required(dataset, "animal_count", "dataset"))
    animal_ids = _required(dataset, "animal_ids", "dataset")
    if animal_count < 1 or not isinstance(animal_ids, list) or len(animal_ids) != animal_count:
        raise ConfigurationError("dataset.animal_count must equal the non-empty animal_ids list length")
    if len(set(map(str, animal_ids))) != len(animal_ids):
        raise ConfigurationError("dataset.animal_ids must be unique")

    cameras = _required(dataset, "cameras", "dataset")
    if not isinstance(cameras, list) or len(cameras) < 2:
        raise ConfigurationError("dataset.cameras must contain at least two cameras")
    camera_names: list[str] = []
    calibration_indices: list[int] = []
    for index, camera in enumerate(cameras):
        if not isinstance(camera, dict):
            raise ConfigurationError(f"dataset.cameras[{index}] must be a mapping")
        name = str(_required(camera, "name", f"dataset.cameras[{index}]"))
        video = Path(_required(camera, "video", f"dataset.cameras[{index}]"))
        calibration_index = int(
            _required(camera, "calibration_index", f"dataset.cameras[{index}]")
        )
        sync_offset = int(_required(camera, "sync_offset_frames", f"dataset.cameras[{index}]"))
        if frame_start + sync_offset < 0:
            raise ConfigurationError(
                f"dataset.cameras[{index}] has a negative effective source start frame"
            )
        camera_names.append(name)
        calibration_indices.append(calibration_index)
        if check_inputs and not video.is_file():
            raise ConfigurationError(f"Camera video does not exist: {video}")
    if len(set(camera_names)) != len(camera_names):
        raise ConfigurationError("Camera names must be unique")
    if len(set(calibration_indices)) != len(calibration_indices):
        raise ConfigurationError("Camera calibration_index values must be unique")

    sync_diagnostics = dataset.get("sync_diagnostics", {})
    if not isinstance(sync_diagnostics, dict):
        raise ConfigurationError("dataset.sync_diagnostics must be a mapping")
    reference_camera = str(sync_diagnostics.get("reference_camera", camera_names[0]))
    if reference_camera not in camera_names:
        raise ConfigurationError(
            "dataset.sync_diagnostics.reference_camera must name a configured camera"
        )
    sync_integer_fields = {
        "sample_frame_count": (900, 20),
        "max_lag_frames": (30, 1),
        "downscale_width": (320, 64),
        "smoothing_window": (5, 1),
        "mismatch_tolerance_frames": (1, 0),
    }
    sync_values: dict[str, int] = {}
    for key, (default, minimum) in sync_integer_fields.items():
        value = int(sync_diagnostics.get(key, default))
        if value < minimum:
            raise ConfigurationError(
                f"dataset.sync_diagnostics.{key} must be at least {minimum}"
            )
        sync_values[key] = value
    if sync_values["smoothing_window"] % 2 == 0:
        raise ConfigurationError(
            "dataset.sync_diagnostics.smoothing_window must be odd"
        )
    if sync_values["sample_frame_count"] <= 4 * sync_values["max_lag_frames"]:
        raise ConfigurationError(
            "dataset.sync_diagnostics.sample_frame_count must exceed four times max_lag_frames"
        )
    minimum_correlation = float(sync_diagnostics.get("minimum_peak_correlation", 0.15))
    minimum_margin = float(sync_diagnostics.get("minimum_peak_margin", 0.008))
    if not -1 <= minimum_correlation <= 1:
        raise ConfigurationError(
            "dataset.sync_diagnostics.minimum_peak_correlation must be in [-1,1]"
        )
    if minimum_margin < 0:
        raise ConfigurationError(
            "dataset.sync_diagnostics.minimum_peak_margin must be non-negative"
        )

    keypoints = _required(pose, "keypoints", "pose")
    if not isinstance(keypoints, list) or not keypoints or len(set(keypoints)) != len(keypoints):
        raise ConfigurationError("pose.keypoints must be a non-empty unique list")
    keypoint_set = set(keypoints)
    skeleton = _required(pose, "skeleton", "pose")
    for edge in skeleton:
        if not isinstance(edge, list) or len(edge) != 2 or not set(edge) <= keypoint_set:
            raise ConfigurationError(f"Invalid pose.skeleton edge: {edge!r}")
    threshold = float(_required(pose, "score_threshold", "pose"))
    if not 0 <= threshold <= 1:
        raise ConfigurationError("pose.score_threshold must be between zero and one")

    calibration_path = Path(_required(calibration, "path", "calibration"))
    calibration_format = str(_required(calibration, "format", "calibration"))
    if calibration_format not in {"matlab", "opencv_yaml"}:
        raise ConfigurationError(f"Unsupported calibration.format: {calibration_format}")
    use_distortion = bool(_required(calibration, "use_distortion", "calibration"))
    if calibration_format == "matlab" and use_distortion:
        raise ConfigurationError(
            "calibration.use_distortion cannot be true when MATLAB calibration has no distortion coefficients"
        )
    if check_inputs and not calibration_path.is_file():
        raise ConfigurationError(f"Calibration file does not exist: {calibration_path}")
    if not str(_required(calibration, "length_unit", "calibration")).strip():
        raise ConfigurationError("calibration.length_unit must be non-empty")
    if (
        "reprojection_warning_px" in calibration
        and float(calibration["reprojection_warning_px"]) <= 0
    ):
        raise ConfigurationError("calibration.reprojection_warning_px must be positive")

    arena = raw.get("arena")
    if arena is not None:
        if not isinstance(arena, dict):
            raise ConfigurationError("config.arena must be a mapping")
        size = _required(arena, "size_mm", "arena")
        if (
            not isinstance(size, list) or len(size) != 3
            or any(not math.isfinite(float(value)) or float(value) <= 0 for value in size)
        ):
            raise ConfigurationError("arena.size_mm must contain three positive finite values")
        if str(_required(arena, "ground_axis", "arena")) not in {"x", "y", "z"}:
            raise ConfigurationError("arena.ground_axis must be x, y, or z")
        ground_keypoints = arena.get("ground_keypoints", [])
        if ground_keypoints and (
            not isinstance(ground_keypoints, list)
            or not set(ground_keypoints) <= keypoint_set
        ):
            raise ConfigurationError("arena.ground_keypoints contains unknown keypoints")
        rois = arena.get("rois", [])
        if not isinstance(rois, list):
            raise ConfigurationError("arena.rois must be a list")
        roi_names = []
        for index, roi in enumerate(rois):
            if not isinstance(roi, dict):
                raise ConfigurationError(f"arena.rois[{index}] must be a mapping")
            name = str(_required(roi, "name", f"arena.rois[{index}]")).strip()
            roi_type = str(_required(roi, "type", f"arena.rois[{index}]"))
            if not name:
                raise ConfigurationError(f"arena.rois[{index}].name must be non-empty")
            roi_names.append(name)
            if roi_type == "box3d":
                lower = roi.get("min_mm")
                upper = roi.get("max_mm")
                if (
                    not isinstance(lower, list) or not isinstance(upper, list)
                    or len(lower) != 3 or len(upper) != 3
                    or any(not math.isfinite(float(value)) for value in lower + upper)
                    or any(float(lo) >= float(hi) for lo, hi in zip(lower, upper))
                ):
                    raise ConfigurationError(f"Invalid box3d ROI: {roi!r}")
            elif roi_type == "sphere":
                center = roi.get("center_mm")
                radius = roi.get("radius_mm")
                if (
                    not isinstance(center, list) or len(center) != 3
                    or any(not math.isfinite(float(value)) for value in center)
                    or radius is None or not math.isfinite(float(radius)) or float(radius) <= 0
                ):
                    raise ConfigurationError(f"Invalid sphere ROI: {roi!r}")
            else:
                raise ConfigurationError(f"Unsupported arena ROI type: {roi_type}")
        if len(set(roi_names)) != len(roi_names):
            raise ConfigurationError("arena ROI names must be unique")

    inference = raw.get("inference", {})
    if not isinstance(inference, dict):
        raise ConfigurationError("config.inference must be a mapping")
    triangulation_mode = inference.get("triangulation_mode", "linear")
    if triangulation_mode not in {"linear", "robust_subset"}:
        raise ConfigurationError(
            f"Unsupported inference.triangulation_mode: {triangulation_mode}"
        )
    triangulation_min_views = int(inference.get("triangulation_min_views", 2))
    if not 2 <= triangulation_min_views <= len(cameras):
        raise ConfigurationError(
            "inference.triangulation_min_views must be between two and camera count"
        )
    if float(inference.get("robust_reprojection_threshold_px", 45.0)) <= 0:
        raise ConfigurationError(
            "inference.robust_reprojection_threshold_px must be positive"
        )
    if float(inference.get("max_mean_reprojection_px", 100.0)) <= 0:
        raise ConfigurationError("inference.max_mean_reprojection_px must be positive")
    matching_mode = str(inference.get("cross_view_matching_mode", "auto"))
    if matching_mode not in {"auto", "exhaustive", "beam"}:
        raise ConfigurationError(
            "inference.cross_view_matching_mode must be auto, exhaustive, or beam"
        )
    maximum_exhaustive = int(
        inference.get("cross_view_matching_max_exhaustive_candidates", 4096)
    )
    beam_width = int(inference.get("cross_view_matching_beam_width", 128))
    minimum_prune_cameras = int(
        inference.get(
            "cross_view_matching_min_cameras_before_prune", min(3, len(cameras))
        )
    )
    if maximum_exhaustive < 1:
        raise ConfigurationError(
            "inference.cross_view_matching_max_exhaustive_candidates must be positive"
        )
    if beam_width < 1:
        raise ConfigurationError(
            "inference.cross_view_matching_beam_width must be positive"
        )
    if not 2 <= minimum_prune_cameras <= len(cameras):
        raise ConfigurationError(
            "inference.cross_view_matching_min_cameras_before_prune must be between "
            "two and camera count"
        )
    exhaustive_candidates = math.factorial(animal_count) ** (len(cameras) - 1)
    if (
        matching_mode == "exhaustive"
        and exhaustive_candidates > maximum_exhaustive
        and not bool(inference.get("cross_view_matching_allow_unsafe_exhaustive", False))
    ):
        raise ConfigurationError(
            f"exhaustive cross-view matching needs {exhaustive_candidates} candidates "
            f"per frame, above configured limit {maximum_exhaustive}"
        )
    resolved_matching_mode = (
        "beam"
        if matching_mode == "auto" and exhaustive_candidates > maximum_exhaustive
        else matching_mode
    )
    if (
        resolved_matching_mode == "beam"
        and exhaustive_candidates > maximum_exhaustive
        and len(cameras) <= minimum_prune_cameras
    ):
        raise ConfigurationError(
            "beam matching cannot prune before the final configured camera; lower "
            "cross_view_matching_min_cameras_before_prune, raise the exhaustive limit, "
            "or add another calibrated camera"
        )

    quality = raw.get("quality", {})
    if not isinstance(quality, dict):
        raise ConfigurationError("config.quality must be a mapping")
    max_nan_fraction = float(quality.get("max_nan_fraction", 0.0))
    if not 0 <= max_nan_fraction <= 1:
        raise ConfigurationError("quality.max_nan_fraction must be in [0,1]")
    for key, default in (
        ("max_mean_reprojection_px", inference.get("max_mean_reprojection_px", 100.0)),
        ("max_p95_reprojection_px", 150.0),
        ("max_frame_mean_reprojection_px", 150.0),
        ("max_camera_p95_reprojection_px", 300.0),
    ):
        if float(quality.get(key, default)) <= 0:
            raise ConfigurationError(f"quality.{key} must be positive")
    if int(quality.get("top_k_reprojection_frames", 4)) < 1:
        raise ConfigurationError("quality.top_k_reprojection_frames must be positive")
    maximum_identity_switches = quality.get("maximum_identity_switch_frames")
    if maximum_identity_switches is not None and int(maximum_identity_switches) < 0:
        raise ConfigurationError(
            "quality.maximum_identity_switch_frames must be null or non-negative"
        )
    for key in ("maximum_point_jump", "maximum_bone_length"):
        value = quality.get(key)
        if value is not None and float(value) <= 0:
            raise ConfigurationError(f"quality.{key} must be null or positive")
    for key in ("reconstruction_npz", "identity_npz"):
        value = quality.get(key)
        if value is not None:
            path_value = Path(value)
            if not _is_absolute_path(path_value):
                raise ConfigurationError(f"quality.{key} must be an absolute path")
            if check_inputs and not path_value.is_file():
                raise ConfigurationError(f"quality.{key} does not exist: {path_value}")
    quality_pose_root = quality.get("pose_root")
    if quality_pose_root is not None:
        quality_pose_root = Path(quality_pose_root)
        if not _is_absolute_path(quality_pose_root):
            raise ConfigurationError("quality.pose_root must be an absolute path")
        if check_inputs and not quality_pose_root.is_dir():
            raise ConfigurationError(f"quality.pose_root does not exist: {quality_pose_root}")

    identity = raw.get("identity")
    if identity is not None:
        if not isinstance(identity, dict):
            raise ConfigurationError("config.identity must be a mapping")
        _reject_unknown_keys(
            identity,
            {
                "source", "class_names", "correction", "corrected_csv",
                "csv_track_order", "reference_id3d", "coordinate_track_order",
                "temporal_motion_scale", "temporal_motion_weight",
                "temporal_switch_penalty", "temporal_max_states",
                "temporal_state_mode", "temporal_beam_width",
                "temporal_candidate_states",
            },
            "identity",
        )
        source = _required(identity, "source", "identity")
        if source not in {"model", "provided_csv"}:
            raise ConfigurationError(f"Unsupported identity.source: {source}")
        if source == "provided_csv":
            corrected_csv = Path(_required(identity, "corrected_csv", "identity"))
            track_order = _required(identity, "csv_track_order", "identity")
            if sorted(map(int, track_order)) != list(range(animal_count)):
                raise ConfigurationError("identity.csv_track_order must be a permutation of animals")
            if check_inputs and not corrected_csv.is_file():
                raise ConfigurationError(f"Corrected identity CSV does not exist: {corrected_csv}")
        else:
            class_names = _required(identity, "class_names", "identity")
            if (
                not isinstance(class_names, list)
                or not class_names
                or len(set(map(str, class_names))) != len(class_names)
            ):
                raise ConfigurationError("identity.class_names must be a non-empty unique list")
            if not set(map(str, animal_ids)) <= set(map(str, class_names)):
                raise ConfigurationError(
                    "Every dataset.animal_ids value must appear in identity.class_names"
                )
            correction = identity.get("correction", "forward_fill")
            if correction not in {
                "forward_fill", "per_frame_assignment", "temporal_viterbi"
            }:
                raise ConfigurationError(
                    f"Unsupported identity.correction: {correction}"
                )
            if correction == "temporal_viterbi":
                if float(identity.get("temporal_motion_scale", 50.0)) <= 0:
                    raise ConfigurationError("identity.temporal_motion_scale must be positive")
                if float(identity.get("temporal_motion_weight", 0.5)) < 0:
                    raise ConfigurationError(
                        "identity.temporal_motion_weight must be non-negative"
                    )
                if float(identity.get("temporal_switch_penalty", 1.0)) < 0:
                    raise ConfigurationError(
                        "identity.temporal_switch_penalty must be non-negative"
                    )
                temporal_max_states = int(identity.get("temporal_max_states", 120))
                if temporal_max_states < 1:
                    raise ConfigurationError("identity.temporal_max_states must be positive")
                temporal_state_mode = str(identity.get("temporal_state_mode", "auto"))
                if temporal_state_mode not in {"auto", "exact", "beam"}:
                    raise ConfigurationError(
                        "identity.temporal_state_mode must be auto, exact, or beam"
                    )
                temporal_beam_width = int(identity.get("temporal_beam_width", 64))
                temporal_candidate_states = int(
                    identity.get("temporal_candidate_states", 256)
                )
                if temporal_beam_width < 1:
                    raise ConfigurationError("identity.temporal_beam_width must be positive")
                if temporal_candidate_states < temporal_beam_width:
                    raise ConfigurationError(
                        "identity.temporal_candidate_states must be at least beam width"
                    )
                required_states = math.factorial(animal_count)
                if temporal_state_mode == "exact" and required_states > temporal_max_states:
                    raise ConfigurationError(
                        f"identity exact temporal_viterbi needs {required_states} permutation "
                        f"states but temporal_max_states={temporal_max_states}"
                    )
            coordinate_order = identity.get(
                "coordinate_track_order", list(range(animal_count))
            )
            if sorted(map(int, coordinate_order)) != list(range(animal_count)):
                raise ConfigurationError(
                    "identity.coordinate_track_order must be a permutation of animals"
                )

    behavior = raw.get("behavior", {})
    if not isinstance(behavior, dict):
        raise ConfigurationError("config.behavior must be a mapping")
    if bool(behavior.get("enabled", False)):
        if animal_count < 2:
            raise ConfigurationError("behavior.enabled requires at least two animals")
        social = _required(behavior, "social_features", "behavior")
        if not isinstance(social, dict):
            raise ConfigurationError("behavior.social_features must be a mapping")
        social_input = social.get("input_id3d")
        if social_input is not None:
            social_input_path = Path(social_input)
            if not _is_absolute_path(social_input_path):
                raise ConfigurationError(
                    "behavior.social_features.input_id3d must be an absolute path"
                )
            if check_inputs and not social_input_path.is_file():
                raise ConfigurationError(
                    f"behavior.social_features.input_id3d does not exist: {social_input_path}"
                )
        center_name = str(_required(social, "center_keypoint", "behavior.social_features"))
        scale_name = str(_required(social, "scale_keypoint", "behavior.social_features"))
        if center_name not in keypoint_set or scale_name not in keypoint_set:
            raise ConfigurationError(
                "behavior social center_keypoint and scale_keypoint must be configured keypoints"
            )
        if float(_required(social, "target_length", "behavior.social_features")) <= 0:
            raise ConfigurationError("behavior.social_features.target_length must be positive")
        if int(_required(social, "speed_smoothing_span", "behavior.social_features")) < 1:
            raise ConfigurationError(
                "behavior.social_features.speed_smoothing_span must be positive"
            )
        coordinates = _required(
            social, "selected_coordinates", "behavior.social_features"
        )
        if not isinstance(coordinates, dict) or not coordinates:
            raise ConfigurationError(
                "behavior.social_features.selected_coordinates must be a non-empty mapping"
            )
        selected_count = 0
        for name, axes in coordinates.items():
            if name not in keypoint_set:
                raise ConfigurationError(f"Unknown social feature keypoint: {name}")
            if (
                not isinstance(axes, list)
                or not axes
                or len(set(axes)) != len(axes)
                or not set(axes) <= {"x", "y", "z"}
            ):
                raise ConfigurationError(
                    f"Selected axes for {name} must be a unique subset of x,y,z"
                )
            selected_count += len(axes)
        if selected_count % 3:
            raise ConfigurationError(
                "behavior social selected coordinate count must be divisible by three"
            )

        if "behavior_l1" in configured_stages or "l1" in behavior:
            l1 = _required(behavior, "l1", "behavior")
            if not isinstance(l1, dict):
                raise ConfigurationError("behavior.l1 must be a mapping")
            if int(_required(l1, "neighbors", "behavior.l1")) < 2:
                raise ConfigurationError("behavior.l1.neighbors must be at least two")
            if float(_required(l1, "umap_min_dist", "behavior.l1")) < 0:
                raise ConfigurationError("behavior.l1.umap_min_dist must be non-negative")
            for key in (
                "cluster_count", "kmeans_repetitions", "maximum_segment_length",
                "batch_length",
            ):
                if int(_required(l1, key, "behavior.l1")) < 1:
                    raise ConfigurationError(f"behavior.l1.{key} must be positive")
            int(_required(l1, "random_seed", "behavior.l1"))

        l2_stages = {"behavior_l2_init", "behavior_l2_aca"}
        if configured_stages & l2_stages or "l2" in behavior:
            l2 = _required(behavior, "l2", "behavior")
            if not isinstance(l2, dict):
                raise ConfigurationError("behavior.l2 must be a mapping")
            cluster_count = int(_required(l2, "cluster_count", "behavior.l2"))
            minimum_length = int(_required(l2, "minimum_length", "behavior.l2"))
            maximum_length = int(_required(l2, "maximum_length", "behavior.l2"))
            if cluster_count < 2:
                raise ConfigurationError("behavior.l2.cluster_count must be at least two")
            if minimum_length < 1 or maximum_length < minimum_length:
                raise ConfigurationError(
                    "behavior.l2 lengths must satisfy 1 <= minimum_length <= maximum_length"
                )
            if float(_required(l2, "kernel_sigma", "behavior.l2")) <= 0:
                raise ConfigurationError("behavior.l2.kernel_sigma must be positive")
            for key in ("kmeans_repetitions", "maximum_iterations"):
                if int(_required(l2, key, "behavior.l2")) < 1:
                    raise ConfigurationError(f"behavior.l2.{key} must be positive")
            int(_required(l2, "random_seed", "behavior.l2"))

        if "behavior_map" in configured_stages or "map" in behavior:
            mapping = _required(behavior, "map", "behavior")
            if not isinstance(mapping, dict):
                raise ConfigurationError("behavior.map must be a mapping")
            for key in ("frame_neighbors", "module_neighbors"):
                if int(_required(mapping, key, "behavior.map")) < 2:
                    raise ConfigurationError(f"behavior.map.{key} must be at least two")
            if float(_required(mapping, "umap_min_dist", "behavior.map")) < 0:
                raise ConfigurationError("behavior.map.umap_min_dist must be non-negative")
            for key in ("dtak_sigma", "density_precision", "density_sigma"):
                if float(_required(mapping, key, "behavior.map")) <= 0:
                    raise ConfigurationError(f"behavior.map.{key} must be positive")
            int(_required(mapping, "random_seed", "behavior.map"))
            if not str(_required(mapping, "parameter_scope", "behavior.map")).strip():
                raise ConfigurationError("behavior.map.parameter_scope must be non-empty")

        if "behavior_consensus" in configured_stages or "consensus" in behavior:
            consensus = _required(behavior, "consensus", "behavior")
            if not isinstance(consensus, dict):
                raise ConfigurationError("behavior.consensus must be a mapping")
            if "behavior_consensus" in configured_stages and not _producer_precedes_consumer(
                configured_stage_order, "behavior_map", "behavior_consensus"
            ):
                raise ConfigurationError(
                    "behavior_map must precede behavior_consensus in pipeline.stages"
                )
            seeds = _required(consensus, "seeds", "behavior.consensus")
            if (
                not isinstance(seeds, list)
                or len(seeds) < 3
                or len(seeds) % 2 == 0
                or any(isinstance(value, bool) or not isinstance(value, int) for value in seeds)
                or len(set(seeds)) != len(seeds)
            ):
                raise ConfigurationError(
                    "behavior.consensus.seeds must contain at least three unique integer seeds "
                    "and have odd length"
                )
            mapping = _required(behavior, "map", "behavior")
            if not isinstance(mapping, dict):
                raise ConfigurationError("behavior.map must be a mapping")
            map_seed = int(_required(mapping, "random_seed", "behavior.map"))
            if map_seed not in seeds:
                raise ConfigurationError(
                    "behavior.consensus.seeds must include behavior.map.random_seed"
                )
            int(_required(consensus, "embedding_seed", "behavior.consensus"))
            if int(_required(
                consensus, "embedding_neighbors", "behavior.consensus"
            )) < 2:
                raise ConfigurationError(
                    "behavior.consensus.embedding_neighbors must be at least two"
                )
            if float(_required(
                consensus, "embedding_min_dist", "behavior.consensus"
            )) < 0:
                raise ConfigurationError(
                    "behavior.consensus.embedding_min_dist must be non-negative"
                )
            maximum_modules = int(_required(
                consensus, "maximum_modules", "behavior.consensus"
            ))
            if maximum_modules < 2:
                raise ConfigurationError(
                    "behavior.consensus.maximum_modules must be at least two"
                )
            configured_clusters = consensus.get("cluster_count")
            if configured_clusters is not None and not (
                2 <= int(configured_clusters) <= maximum_modules
            ):
                raise ConfigurationError(
                    "behavior.consensus.cluster_count must be null or in "
                    "[2, maximum_modules]"
                )
            for key in ("minimum_mean_member_ari", "minimum_leave_one_out_ari"):
                threshold = float(_required(consensus, key, "behavior.consensus"))
                if not 0 <= threshold <= 1:
                    raise ConfigurationError(
                        f"behavior.consensus.{key} must be in [0, 1]"
                    )

    training = raw.get("training", {})
    if not isinstance(training, dict):
        raise ConfigurationError("config.training must be a mapping")
    if bool(training.get("enabled", False)):
        source_camera = str(_required(training, "source_camera", "training"))
        if source_camera not in camera_names:
            raise ConfigurationError(f"training.source_camera is unknown: {source_camera}")
        training_start = int(_required(training, "frame_start", "training"))
        training_count = int(_required(training, "frame_count", "training"))
        if training_start < 0 or training_count < 3:
            raise ConfigurationError(
                "training.frame_start must be non-negative and frame_count at least three"
            )
        yolact = _required(training, "yolact", "training")
        coca = _required(training, "coca", "training")
        vistr = _required(training, "vistr", "training")
        for name, value in (("yolact", yolact), ("coca", coca), ("vistr", vistr)):
            if not isinstance(value, dict):
                raise ConfigurationError(f"training.{name} must be a mapping")
        yolact_checkpoint = Path(_required(yolact, "checkpoint", "training.yolact"))
        if check_inputs and not yolact_checkpoint.is_file():
            raise ConfigurationError(f"YOLACT checkpoint does not exist: {yolact_checkpoint}")
        yolact_threshold = float(_required(yolact, "threshold", "training.yolact"))
        if not 0 < yolact_threshold <= 1:
            raise ConfigurationError("training.yolact.threshold must be in (0, 1]")
        labels_json = yolact.get("labels_json")
        if labels_json and check_inputs and not Path(labels_json).is_file():
            raise ConfigurationError(f"YOLACT labels JSON does not exist: {labels_json}")
        if int(yolact.get("labels_mask_start_frame", training_start)) < 0:
            raise ConfigurationError("training.yolact.labels_mask_start_frame must be non-negative")
        yolact_fraction = float(yolact.get("training_fraction", 0.8))
        if not 0 < yolact_fraction < 1:
            raise ConfigurationError("training.yolact.training_fraction must be in (0, 1)")
        for key in ("iterations", "batch_size", "save_interval", "print_interval"):
            if int(yolact.get(key, 1)) < 1:
                raise ConfigurationError(f"training.yolact.{key} must be positive")
        if int(yolact.get("workers", 0)) < 0:
            raise ConfigurationError("training.yolact.workers must be non-negative")
        yolact_dataset_root = yolact.get("dataset_root")
        if yolact_dataset_root is not None:
            yolact_dataset_root = Path(yolact_dataset_root)
            if not _is_absolute_path(yolact_dataset_root):
                raise ConfigurationError(
                    "training.yolact.dataset_root must be an absolute path"
                )
            if check_inputs and not yolact_dataset_root.is_dir():
                raise ConfigurationError(
                    f"YOLACT dataset root does not exist: {yolact_dataset_root}"
                )
        yolact_train_initial = yolact.get("training_initial_checkpoint")
        yolact_train_resume = yolact.get("training_resume_checkpoint")
        yolact_from_scratch = bool(yolact.get("random_model_initialization", False))
        if "yolact_train" in configured_stages:
            yolact_mode = _validate_initialization_choice(
                context="training.yolact",
                initial=yolact_train_initial,
                resume=yolact_train_resume,
                from_scratch=yolact_from_scratch,
                from_scratch_key="random_model_initialization",
            )
            if yolact_mode != "from_scratch":
                selected_yolact_train = Path(
                    yolact_train_initial or yolact_train_resume
                )
                if check_inputs and not selected_yolact_train.is_file():
                    raise ConfigurationError(
                        "YOLACT training checkpoint does not exist: "
                        f"{selected_yolact_train}"
                    )
        yolact_backbone = yolact.get("backbone_checkpoint")
        if yolact_backbone and not yolact_from_scratch:
            raise ConfigurationError(
                "training.yolact.backbone_checkpoint is only valid with "
                "random_model_initialization=true"
            )
        if yolact_backbone and check_inputs and not Path(yolact_backbone).is_file():
            raise ConfigurationError(
                f"YOLACT backbone checkpoint does not exist: {yolact_backbone}"
            )
        if not str(_required(coca, "category_name", "training.coca")).strip():
            raise ConfigurationError("training.coca.category_name must be non-empty")
        coca_labels = coca.get("segmentation_json")
        coca_source_manifest = coca.get("source_manifest")
        if coca_labels and coca_source_manifest:
            raise ConfigurationError(
                "training.coca segmentation_json and source_manifest are mutually exclusive"
            )
        if coca_labels and check_inputs and not Path(coca_labels).is_file():
            raise ConfigurationError(f"COCA segmentation JSON does not exist: {coca_labels}")
        if coca_source_manifest:
            coca_source_manifest = Path(coca_source_manifest)
            if not _is_absolute_path(coca_source_manifest):
                raise ConfigurationError("training.coca.source_manifest must be an absolute path")
            if check_inputs and not coca_source_manifest.is_file():
                raise ConfigurationError(
                    f"COCA source manifest does not exist: {coca_source_manifest}"
                )
        if int(coca.get("mask_start_frame", training_start)) < 0:
            raise ConfigurationError("training.coca.mask_start_frame must be non-negative")
        if int(coca.get("background_sample_count", 120)) < 3:
            raise ConfigurationError(
                "training.coca.background_sample_count must be at least three"
            )
        minimum_visible_fraction = float(
            coca.get(
                "minimum_visible_mask_fraction", 0.10 if coca_source_manifest else 0.0
            )
        )
        if (
            not math.isfinite(minimum_visible_fraction)
            or not 0 <= minimum_visible_fraction < 1
        ):
            raise ConfigurationError(
                "training.coca.minimum_visible_mask_fraction must be finite and in [0,1)"
            )
        if coca_source_manifest and minimum_visible_fraction <= 0:
            raise ConfigurationError(
                "Formal manifest COCA requires a positive minimum_visible_mask_fraction"
            )
        if int(coca.get("maximum_trajectory_attempts", 16)) < 1:
            raise ConfigurationError(
                "training.coca.maximum_trajectory_attempts must be positive"
            )
        clip_length = int(coca.get("clip_length", training_count))
        clip_count = int(coca.get("clip_count", 1))
        clip_stride = int(coca.get("clip_stride", clip_length))
        if clip_length < 3 or clip_count < 1 or clip_stride < clip_length:
            raise ConfigurationError(
                "training.coca requires clip_length>=3, clip_count>=1, stride>=length"
            )
        if clip_count != 1 and clip_count < 3:
            raise ConfigurationError("training.coca.clip_count must be one or at least three")
        if not coca_source_manifest:
            required_span = (clip_count - 1) * clip_stride + clip_length
            if required_span > training_count:
                raise ConfigurationError(
                    f"training.coca needs {required_span} source frames, "
                    f"training.frame_count={training_count}"
                )
        if clip_count > 1 and not coca_source_manifest:
            validation_fraction = float(coca.get("validation_fraction", 0.1))
            test_fraction = float(coca.get("test_fraction", 0.1))
            if (
                validation_fraction <= 0 or test_fraction <= 0
                or validation_fraction + test_fraction >= 1
            ):
                raise ConfigurationError(
                    "training.coca validation/test fractions must be positive and sum below one"
                )
            if "coca_dataset" in configured_stages:
                raise ConfigurationError(
                    "Formal multi-clip COCA requires training.coca.source_manifest so complete "
                    "source sessions, not adjacent clips from one video, define train/valid/test"
                )
        for key in ("epochs", "batch_size"):
            if int(_required(vistr, key, "training.vistr")) < 1:
                raise ConfigurationError(f"training.vistr.{key} must be positive")
        if int(_required(vistr, "workers", "training.vistr")) < 0:
            raise ConfigurationError("training.vistr.workers must be non-negative")
        # 学习率会直接传入官方VisTR优化器。这里在启动GPU长任务之前拒绝0、负数、
        # NaN和Inf，避免训练数小时后才从无效loss中发现配置错误。
        for key in ("learning_rate", "backbone_learning_rate"):
            if vistr.get(key) is not None:
                value = float(vistr[key])
                if not math.isfinite(value) or value <= 0:
                    raise ConfigurationError(f"training.vistr.{key} must be finite and positive")
        initial = vistr.get("initial_checkpoint")
        resume_checkpoint = vistr.get("resume_checkpoint")
        coco_pretrained = vistr.get("coco_pretrained_checkpoint")
        vistr_from_scratch = bool(vistr.get("random_model_initialization", False))
        if "vistr_train" in configured_stages:
            selected_count = sum(
                map(bool, (initial, resume_checkpoint, coco_pretrained, vistr_from_scratch))
            )
            if selected_count != 1:
                raise ConfigurationError(
                    "training.vistr requires exactly one of initial_checkpoint, "
                    "resume_checkpoint, coco_pretrained_checkpoint, or "
                    "random_model_initialization=true"
                )
            if initial or resume_checkpoint or coco_pretrained:
                selected_checkpoint = Path(initial or resume_checkpoint or coco_pretrained)
                if check_inputs and not selected_checkpoint.is_file():
                    raise ConfigurationError(
                        f"VisTR training checkpoint does not exist: {selected_checkpoint}"
                    )
        architecture_checkpoint = vistr.get("architecture_checkpoint")
        if (
            "vistr_train" in configured_stages
            and (vistr_from_scratch or coco_pretrained)
            and not architecture_checkpoint
        ):
            raise ConfigurationError(
                "training.vistr random/COCO initialization requires architecture_checkpoint; "
                "its args define the SBeA model architecture"
            )
        if architecture_checkpoint and not (vistr_from_scratch or coco_pretrained):
            raise ConfigurationError(
                "training.vistr.architecture_checkpoint is only valid with "
                "random_model_initialization=true or coco_pretrained_checkpoint"
            )
        if (
            architecture_checkpoint
            and check_inputs
            and not Path(architecture_checkpoint).is_file()
        ):
            raise ConfigurationError(
                f"VisTR architecture checkpoint does not exist: {architecture_checkpoint}"
            )
        maximum_samples = vistr.get("maximum_samples")
        if maximum_samples is not None and int(maximum_samples) < 1:
            raise ConfigurationError("training.vistr.maximum_samples must be positive or null")
        vistr_dataset_root = vistr.get("dataset_root")
        if vistr_dataset_root is not None:
            vistr_dataset_root = Path(vistr_dataset_root)
            if not _is_absolute_path(vistr_dataset_root):
                raise ConfigurationError(
                    "training.vistr.dataset_root must be an absolute path"
                )
            if check_inputs and not vistr_dataset_root.is_dir():
                raise ConfigurationError(
                    f"VisTR dataset root does not exist: {vistr_dataset_root}"
                )
        reid_training = training.get("reid")
        if reid_training is not None:
            if not isinstance(reid_training, dict):
                raise ConfigurationError("training.reid must be a mapping")
            reid_sessions = _validate_reid_sessions(
                reid_training=reid_training,
                camera_order=[str(camera["name"]) for camera in cameras],
                animal_ids=[str(value) for value in animal_ids],
                configured_stage_order=configured_stage_order,
                output_dir=output_dir,
                check_inputs=check_inputs,
            )
            source_roots = reid_training.get("source_roots", [])
            if not isinstance(source_roots, list):
                raise ConfigurationError("training.reid.source_roots must be a list")
            if not source_roots and not reid_sessions:
                raise ConfigurationError(
                    "training.reid requires source_roots or explicit sessions"
                )
            for source in source_roots:
                source_path = Path(source)
                if not _is_absolute_path(source_path):
                    raise ConfigurationError(
                        "training.reid.source_roots entries must be absolute"
                    )
                if check_inputs and not source_path.is_dir():
                    raise ConfigurationError(f"ReID source root does not exist: {source_path}")
            for key in ("epochs", "batch_size", "prefetch_factor", "checkpoint_every"):
                if key not in reid_training and key in {"prefetch_factor", "checkpoint_every"}:
                    continue
                if int(_required(reid_training, key, "training.reid")) < 1:
                    raise ConfigurationError(f"training.reid.{key} must be positive")
            if int(_required(reid_training, "workers", "training.reid")) < 0:
                raise ConfigurationError("training.reid.workers must be non-negative")
            for key in ("learning_rate", "backbone_learning_rate"):
                if reid_training.get(key) is not None:
                    value = float(reid_training[key])
                    if not math.isfinite(value) or value <= 0:
                        raise ConfigurationError(
                            f"training.reid.{key} must be finite and positive"
                        )
            if reid_training.get("weight_decay") is not None:
                weight_decay = float(reid_training["weight_decay"])
                if not math.isfinite(weight_decay) or weight_decay < 0:
                    raise ConfigurationError(
                        "training.reid.weight_decay must be finite and non-negative"
                    )
            if reid_training.get("label_smoothing") is not None:
                label_smoothing = float(reid_training["label_smoothing"])
                if not math.isfinite(label_smoothing) or not 0 <= label_smoothing < 1:
                    raise ConfigurationError(
                        "training.reid.label_smoothing must be in [0, 1)"
                    )
            for key in (
                "horizontal_flip", "freeze_backbone", "amp", "channels_last",
                "allow_tf32", "cudnn_benchmark",
            ):
                if key in reid_training and not isinstance(reid_training[key], bool):
                    raise ConfigurationError(f"training.reid.{key} must be boolean")
            reid_initial = reid_training.get("initial_checkpoint")
            reid_resume = reid_training.get("resume_checkpoint")
            reid_imagenet = reid_training.get("imagenet_checkpoint")
            if "reid_train" in configured_stages:
                # 身份模型的论文忠实初始化还包括“ImageNet骨干+随机身份头”，不能把它
                # 归类为任务checkpoint，也不能与全参数随机初始化同时开启。
                reid_selected = sum(
                    map(
                        bool,
                        (
                            reid_initial,
                            reid_resume,
                            reid_imagenet,
                            reid_training.get("random_model_initialization", False),
                        ),
                    )
                )
                if reid_selected != 1:
                    raise ConfigurationError(
                        "training.reid requires exactly one of initial_checkpoint, "
                        "resume_checkpoint, imagenet_checkpoint, or "
                        "random_model_initialization=true"
                    )
                reid_checkpoint_value = reid_initial or reid_resume or reid_imagenet
                if reid_checkpoint_value:
                    reid_checkpoint = Path(reid_checkpoint_value)
                    if check_inputs and not reid_checkpoint.is_file():
                        raise ConfigurationError(
                            f"ReID training checkpoint does not exist: {reid_checkpoint}"
                        )
        dlc_training = training.get("dlc")
        if dlc_training is not None:
            if not isinstance(dlc_training, dict):
                raise ConfigurationError("training.dlc must be a mapping")
            pose_npz_value = dlc_training.get("pose_npz")
            project_config_value = dlc_training.get("project_config")
            if bool(pose_npz_value) == bool(project_config_value):
                raise ConfigurationError(
                    "training.dlc requires exactly one of pose_npz or project_config"
                )
            if pose_npz_value:
                pose_npz = Path(pose_npz_value)
                if check_inputs and not pose_npz.is_file():
                    raise ConfigurationError(
                        f"DLC source pose NPZ does not exist: {pose_npz}"
                    )
                if int(_required(dlc_training, "crop_size", "training.dlc")) < 32:
                    raise ConfigurationError("training.dlc.crop_size must be at least 32")
                fraction = float(
                    _required(dlc_training, "training_fraction", "training.dlc")
                )
                if not 0 < fraction < 1:
                    raise ConfigurationError(
                        "training.dlc.training_fraction must be in (0, 1)"
                    )
            else:
                project_config = Path(project_config_value)
                if not _is_absolute_path(project_config):
                    raise ConfigurationError(
                        "training.dlc.project_config must be an absolute path"
                    )
                if check_inputs and not project_config.is_file():
                    raise ConfigurationError(
                        f"DLC project config does not exist: {project_config}"
                    )
            for key in ("max_iterations", "display_iterations", "save_iterations"):
                if int(_required(dlc_training, key, "training.dlc")) < 1:
                    raise ConfigurationError(f"training.dlc.{key} must be positive")
            dlc_initial = dlc_training.get("initial_checkpoint_prefix")
            dlc_resume = dlc_training.get("resume_checkpoint_prefix")
            if "dlc_train" in configured_stages:
                dlc_mode = _validate_initialization_choice(
                    context="training.dlc",
                    initial=dlc_initial,
                    resume=dlc_resume,
                    from_scratch=bool(
                        dlc_training.get("default_backbone_initialization", False)
                    ),
                    from_scratch_key="default_backbone_initialization",
                )
                if dlc_mode != "from_scratch":
                    dlc_checkpoint = Path(dlc_initial or dlc_resume)
                    if check_inputs and not Path(
                        str(dlc_checkpoint) + ".index"
                    ).is_file():
                        raise ConfigurationError(
                            f"DLC checkpoint index does not exist: {dlc_checkpoint}.index"
                        )

    for stage in ("segmentation", "pose", "identity"):
        model = _required(models, stage, "models")
        if not isinstance(model, dict):
            raise ConfigurationError(f"models.{stage} must be a mapping")
        if stage == "pose":
            prefix = Path(_required(model, "checkpoint_prefix", f"models.{stage}"))
            if (
                check_inputs
                and not Path(str(prefix) + ".meta").is_file()
                and not _is_declared_future_model(
                    stage=stage, path=prefix, raw=raw, output_dir=output_dir
                )
            ):
                raise ConfigurationError(f"Pose checkpoint .meta does not exist: {prefix}.meta")
        else:
            checkpoint = Path(_required(model, "checkpoint", f"models.{stage}"))
            if (
                check_inputs
                and not checkpoint.is_file()
                and not _is_declared_future_model(
                    stage=stage, path=checkpoint, raw=raw, output_dir=output_dir
                )
            ):
                raise ConfigurationError(f"Model checkpoint does not exist: {checkpoint}")

    return PipelineConfig(path=path, raw=raw)
