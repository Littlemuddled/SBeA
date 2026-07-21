"""社会特征、L1/L2切分、官方DTAK/ACA和行为图谱阶段。"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

from sbea_linux.config import ConfigurationError, PipelineConfig
from sbea_linux.pipeline.runtime import (
    atomic_json,
    checked_output_files,
    checked_summary,
    requested_frame_count,
    run_command,
)
from sbea_linux.provenance import fingerprint_file

def social_selection(config: PipelineConfig) -> list[int]:
    """把按关键点名称配置的 xyz 选择转换为官方展平坐标掩码。"""
    coordinates = config.raw["behavior"]["social_features"]["selected_coordinates"]
    return [
        int(axis in coordinates.get(keypoint, []))
        for keypoint in config.keypoints
        for axis in ("x", "y", "z")
    ]


def behavior_parameters(config: PipelineConfig, section: str) -> dict[str, Any]:
    """读取行为子阶段参数，并在缺失/禁用时尽早报错。"""
    behavior = config.raw.get("behavior", {})
    if not isinstance(behavior, dict) or not bool(behavior.get("enabled", False)):
        raise ConfigurationError(f"{section} stage requires behavior.enabled: true")
    parameters = behavior.get(section)
    if not isinstance(parameters, dict):
        raise ConfigurationError(f"{section} stage requires behavior.{section} parameters")
    return parameters


def run_social_features(config: PipelineConfig, resume: bool) -> None:
    """由带身份3D构造中心化姿态、速度和动物间距离社会特征。"""
    behavior = config.raw.get("behavior", {})
    if not bool(behavior.get("enabled", False)):
        raise ConfigurationError("social_features stage requires behavior.enabled: true")
    stage_root = config.output_dir / "stages" / "social_features"
    status_path = stage_root / "status.json"
    summary_path = stage_root / "social_features_summary.json"
    expected = {
        "animal_count": config.raw["dataset"]["animal_count"],
        "keypoint_count": len(config.keypoints),
    }
    if resume and status_path.is_file():
        status = json.loads(status_path.read_text(encoding="utf-8"))
        if status.get("success") is True:
            checked_summary(summary_path, expected)
            print("resume: validated social_features outputs")
            return

    stem = str(config.raw["dataset"].get("output_stem", config.raw["project"]["name"]))
    configured_id3d = behavior["social_features"].get("input_id3d")
    if configured_id3d is not None:
        id3d = Path(configured_id3d)
    elif config.raw["identity"]["source"] == "model":
        id3d = config.output_dir / "stages" / "identity" / f"{stem}-model-id3d.mat"
    else:
        id3d = config.output_dir / "stages" / "reconstruction" / f"{stem}-id3d.mat"
    if not id3d.is_file() or id3d.stat().st_size == 0:
        raise RuntimeError(f"Missing non-empty identity 3D input: {id3d}")
    social = behavior["social_features"]
    command = [
        sys.executable,
        "-m", "sbea_linux.behavior.social_features_cli",
        "--id3d", str(id3d),
        "--output-dir", str(stage_root),
        "--fps", str(config.raw["dataset"]["fps"]),
        "--animal-count", str(config.raw["dataset"]["animal_count"]),
        "--keypoint-count", str(len(config.keypoints)),
        "--center-keypoint", str(config.keypoints.index(social["center_keypoint"])),
        "--scale-keypoint", str(config.keypoints.index(social["scale_keypoint"])),
        "--target-length", str(social["target_length"]),
        "--speed-smoothing-span", str(social["speed_smoothing_span"]),
        "--selection", ",".join(map(str, social_selection(config))),
    ]
    started = time.time()
    run_command(command, stage_root / "logs" / "social_features.log")
    summary = checked_summary(summary_path, expected)
    maximum = requested_frame_count(config)
    if maximum is not None and summary.get("frame_count") != maximum:
        raise RuntimeError(
            f"Social feature frame_count={summary.get('frame_count')} expected={maximum}"
        )
    if summary.get("nan_count") != 0 or summary.get("inf_count") != 0:
        raise RuntimeError("Social features contain non-finite values")
    atomic_json(
        status_path,
        {
            "success": True,
            "started_at": started,
            "finished_at": time.time(),
            "summary": str(summary_path),
        },
    )


def run_behavior_l1(config: PipelineConfig, resume: bool) -> None:
    """对 movement/speed/distance 三模态执行 L1 UMAP、KMeans 和边界合并。"""
    parameters = behavior_parameters(config, "l1")
    stage_root = config.output_dir / "stages" / "behavior_l1"
    status_path = stage_root / "status.json"
    summary_path = stage_root / "l1_summary.json"
    maximum = requested_frame_count(config)
    expected = {"frame_count": maximum} if maximum is not None else {}
    if resume and status_path.is_file():
        status = json.loads(status_path.read_text(encoding="utf-8"))
        if status.get("success") is True:
            summary = checked_summary(summary_path, expected)
            checked_output_files(stage_root, summary)
            print("resume: validated behavior_l1 outputs")
            return
    source = config.output_dir / "stages" / "social_features" / "social_features.npz"
    if not source.is_file() or source.stat().st_size == 0:
        raise RuntimeError(f"Missing non-empty social feature input: {source}")
    command = [
        sys.executable,
        "-m", "sbea_linux.behavior.level1_cli",
        "--social-features", str(source),
        "--output-dir", str(stage_root),
        "--neighbors", str(parameters["neighbors"]),
        "--umap-min-dist", str(parameters["umap_min_dist"]),
        "--cluster-count", str(parameters["cluster_count"]),
        "--kmeans-repetitions", str(parameters["kmeans_repetitions"]),
        "--maximum-segment-length", str(parameters["maximum_segment_length"]),
        "--batch-length", str(parameters["batch_length"]),
        "--random-seed", str(parameters["random_seed"]),
    ]
    started = time.time()
    run_command(command, stage_root / "logs" / "behavior_l1.log")
    summary = checked_summary(summary_path, expected)
    checked_output_files(stage_root, summary)
    if int(summary.get("union_segment_count", 0)) < 1:
        raise RuntimeError("Behavior L1 produced no segments")
    atomic_json(status_path, {"success": True, "started_at": started,
                              "finished_at": time.time(), "summary": str(summary_path)})


def run_behavior_l2_init(config: PipelineConfig, resume: bool) -> None:
    """按发布版传播相似度算法初始化 L2 段和类别，供 ACA 迭代使用。"""
    parameters = behavior_parameters(config, "l2")
    stage_root = config.output_dir / "stages" / "behavior_l2_init"
    status_path = stage_root / "status.json"
    summary_path = stage_root / "l2_initial_summary.json"
    if resume and status_path.is_file():
        status = json.loads(status_path.read_text(encoding="utf-8"))
        if status.get("success") is True:
            checked_summary(summary_path, {"success": True})
            for modality in ("movement", "speed", "distance"):
                path = stage_root / f"l2_initial_{modality}.npz"
                if not path.is_file() or path.stat().st_size == 0:
                    raise RuntimeError(f"Missing L2 initialization output: {path}")
            print("resume: validated behavior_l2_init outputs")
            return
    l1_root = config.output_dir / "stages" / "behavior_l1"
    if not (l1_root / "l1_summary.json").is_file():
        raise RuntimeError(f"Missing behavior L1 input: {l1_root}")
    command = [
        sys.executable,
        "-m", "sbea_linux.behavior.level2_initialization_cli",
        "--l1-dir", str(l1_root),
        "--output-dir", str(stage_root),
        "--cluster-count", str(parameters["cluster_count"]),
        "--minimum-length", str(parameters["minimum_length"]),
        "--maximum-length", str(parameters["maximum_length"]),
        "--kernel-sigma", str(parameters["kernel_sigma"]),
        "--kmeans-repetitions", str(parameters["kmeans_repetitions"]),
        "--random-seed", str(parameters["random_seed"]),
    ]
    started = time.time()
    run_command(command, stage_root / "logs" / "behavior_l2_init.log")
    checked_summary(summary_path, {"success": True})
    for modality in ("movement", "speed", "distance"):
        path = stage_root / f"l2_initial_{modality}.npz"
        if not path.is_file() or path.stat().st_size == 0:
            raise RuntimeError(f"Missing L2 initialization output: {path}")
    atomic_json(status_path, {"success": True, "started_at": started,
                              "finished_at": time.time(), "summary": str(summary_path)})


def run_behavior_l2_aca(config: PipelineConfig, device: str, resume: bool) -> None:
    """运行官方语义的 ACA 递推；segment-DTAK 可在 cuda:N 上批量计算。"""
    parameters = behavior_parameters(config, "l2")
    stage_root = config.output_dir / "stages" / "behavior_l2_aca"
    status_path = stage_root / "status.json"
    summary_path = stage_root / "l2_summary.json"
    maximum = requested_frame_count(config)
    expected: dict[str, Any] = {"success": True}
    if maximum is not None:
        expected["frame_count"] = maximum
    if resume and status_path.is_file():
        status = json.loads(status_path.read_text(encoding="utf-8"))
        if status.get("success") is True:
            summary = checked_summary(summary_path, expected)
            checked_output_files(stage_root, summary)
            print("resume: validated behavior_l2_aca outputs")
            return
    l1_root = config.output_dir / "stages" / "behavior_l1"
    initial_root = config.output_dir / "stages" / "behavior_l2_init"
    command = [
        sys.executable,
        "-m", "sbea_linux.behavior.level2_aca_cli",
        "--l1-dir", str(l1_root),
        "--initial-dir", str(initial_root),
        "--output-dir", str(stage_root),
        "--cluster-count", str(parameters["cluster_count"]),
        "--maximum-length", str(parameters["maximum_length"]),
        "--maximum-iterations", str(parameters["maximum_iterations"]),
        "--device", device,
    ]
    started = time.time()
    run_command(command, stage_root / "logs" / "behavior_l2_aca.log")
    summary = checked_summary(summary_path, expected)
    checked_output_files(stage_root, summary)
    if int(summary.get("union_segment_count", 0)) < 1:
        raise RuntimeError("Behavior L2 ACA produced no segments")
    atomic_json(status_path, {"success": True, "started_at": started,
                              "finished_at": time.time(), "summary": str(summary_path)})


def run_behavior_map(config: PipelineConfig, resume: bool) -> None:
    """计算模块 DTAK、UMAP、密度聚类和有向行为转换图。"""
    parameters = behavior_parameters(config, "map")
    stage_root = config.output_dir / "stages" / "behavior_map"
    status_path = stage_root / "status.json"
    summary_path = stage_root / "behavior_summary.json"
    maximum = requested_frame_count(config)
    expected = {"frame_count": maximum, "nan_count": 0} if maximum is not None else {"nan_count": 0}
    if resume and status_path.is_file():
        status = json.loads(status_path.read_text(encoding="utf-8"))
        if status.get("success") is True:
            summary = checked_summary(summary_path, expected)
            checked_output_files(stage_root, summary)
            print("resume: validated behavior_map outputs")
            return
    social = config.output_dir / "stages" / "social_features" / "social_features.npz"
    segments = config.output_dir / "stages" / "behavior_l2_aca" / "l2_segments.csv"
    if not social.is_file() or not segments.is_file():
        raise RuntimeError("Behavior map requires social_features.npz and converged l2_segments.csv")
    command = [
        sys.executable,
        "-m", "sbea_linux.behavior.atlas_cli",
        "--social-features", str(social),
        "--l2-segments", str(segments),
        "--output-dir", str(stage_root),
        "--random-seed", str(parameters["random_seed"]),
        "--frame-neighbors", str(parameters["frame_neighbors"]),
        "--module-neighbors", str(parameters["module_neighbors"]),
        "--umap-min-dist", str(parameters["umap_min_dist"]),
        "--dtak-sigma", str(parameters["dtak_sigma"]),
        "--density-precision", str(parameters["density_precision"]),
        "--density-sigma", str(parameters["density_sigma"]),
        "--parameter-scope", str(parameters["parameter_scope"]),
    ]
    started = time.time()
    run_command(command, stage_root / "logs" / "behavior_map.log")
    summary = checked_summary(summary_path, expected)
    checked_output_files(stage_root, summary)
    if int(summary.get("cluster_count", 0)) < 1:
        raise RuntimeError("Behavior mapping produced no clusters")
    atomic_json(status_path, {"success": True, "started_at": started,
                              "finished_at": time.time(), "summary": str(summary_path)})


def _valid_behavior_map_member(
    root: Path,
    *,
    seed: int,
    social_features: Path,
    l2_segments: Path,
    expected_frames: int | None,
) -> bool:
    """严格检查一个单seed图谱，供中断后的成员级续跑使用。"""

    try:
        expected: dict[str, Any] = {"nan_count": 0}
        if expected_frames is not None:
            expected["frame_count"] = expected_frames
        summary = checked_summary(root / "behavior_summary.json", expected)
        if summary.get("parameters", {}).get("random_seed") != seed:
            return False
        fingerprints = summary.get("input_fingerprints")
        if not isinstance(fingerprints, dict):
            return False
        # 不只比较路径：同名社会特征或L2文件被覆盖后必须重算该成员。
        for name, source in (
            ("social_features", social_features),
            ("l2_segments", l2_segments),
        ):
            recorded = fingerprints.get(name)
            current = fingerprint_file(source)
            if not isinstance(recorded, dict) or any(
                recorded.get(key) != current.get(key)
                for key in ("size_bytes", "sha256")
            ):
                return False
        checked_output_files(root, summary)
        return int(summary.get("cluster_count", 0)) >= 1
    except (ConfigurationError, RuntimeError, OSError, ValueError, KeyError):
        return False


def run_behavior_consensus(config: PipelineConfig, resume: bool) -> None:
    """重复官方Mapper的单seed流程，再构建确定性的共聚类行为图谱。"""

    parameters = behavior_parameters(config, "consensus")
    mapping = behavior_parameters(config, "map")
    stage_root = config.output_dir / "stages" / "behavior_consensus"
    status_path = stage_root / "status.json"
    summary_path = stage_root / "behavior_consensus_summary.json"
    maximum = requested_frame_count(config)
    expected: dict[str, Any] = {"success": True, "quality_passed": True}
    if maximum is not None:
        expected["frame_count"] = maximum
    if resume and status_path.is_file():
        status = json.loads(status_path.read_text(encoding="utf-8"))
        if status.get("success") is True:
            summary = checked_summary(summary_path, expected)
            checked_output_files(stage_root, summary)
            print("resume: validated behavior_consensus outputs")
            return

    social = config.output_dir / "stages" / "social_features" / "social_features.npz"
    segments = config.output_dir / "stages" / "behavior_l2_aca" / "l2_segments.csv"
    base_root = config.output_dir / "stages" / "behavior_map"
    if not social.is_file() or not segments.is_file():
        raise RuntimeError(
            "Behavior consensus requires social_features.npz and converged l2_segments.csv"
        )
    base_seed = int(mapping["random_seed"])
    if not _valid_behavior_map_member(
        base_root,
        seed=base_seed,
        social_features=social,
        l2_segments=segments,
        expected_frames=maximum,
    ):
        raise RuntimeError(
            "behavior_map基线缺少内容指纹或输出不完整，请先用当前版本重新运行该阶段"
        )

    seeds = [int(value) for value in parameters["seeds"]]
    member_roots: list[Path] = []
    for seed in seeds:
        if seed == base_seed:
            member_roots.append(base_root)
            continue
        member_root = stage_root / "members" / f"seed_{seed}"
        if not (
            resume
            and _valid_behavior_map_member(
                member_root,
                seed=seed,
                social_features=social,
                l2_segments=segments,
                expected_frames=maximum,
            )
        ):
            command = [
                sys.executable,
                "-m", "sbea_linux.behavior.atlas_cli",
                "--social-features", str(social),
                "--l2-segments", str(segments),
                "--output-dir", str(member_root),
                "--random-seed", str(seed),
                "--frame-neighbors", str(mapping["frame_neighbors"]),
                "--module-neighbors", str(mapping["module_neighbors"]),
                "--umap-min-dist", str(mapping["umap_min_dist"]),
                "--dtak-sigma", str(mapping["dtak_sigma"]),
                "--density-precision", str(mapping["density_precision"]),
                "--density-sigma", str(mapping["density_sigma"]),
                "--parameter-scope", f"{mapping['parameter_scope']}; consensus member seed={seed}",
            ]
            run_command(command, stage_root / "logs" / f"member_seed_{seed}.log")
            if not _valid_behavior_map_member(
                member_root,
                seed=seed,
                social_features=social,
                l2_segments=segments,
                expected_frames=maximum,
            ):
                raise RuntimeError(f"共识成员seed={seed}运行后仍未通过输出契约")
        else:
            print(f"resume: validated behavior consensus member seed={seed}")
        member_roots.append(member_root)

    command = [sys.executable, "-m", "sbea_linux.behavior.consensus_cli"]
    for root in member_roots:
        command.extend(["--map-root", str(root)])
    command.extend(
        [
            "--output-dir", str(stage_root),
            "--embedding-seed", str(parameters["embedding_seed"]),
            "--embedding-neighbors", str(parameters["embedding_neighbors"]),
            "--embedding-min-dist", str(parameters["embedding_min_dist"]),
            "--maximum-modules", str(parameters["maximum_modules"]),
            "--minimum-mean-member-ari", str(parameters["minimum_mean_member_ari"]),
            "--minimum-leave-one-out-ari", str(parameters["minimum_leave_one_out_ari"]),
        ]
    )
    if parameters.get("cluster_count") is not None:
        command.extend(["--cluster-count", str(parameters["cluster_count"])])
    started = time.time()
    run_command(command, stage_root / "logs" / "behavior_consensus.log")
    summary = checked_summary(summary_path, expected)
    checked_output_files(stage_root, summary)
    atomic_json(
        status_path,
        {
            "success": True,
            "started_at": started,
            "finished_at": time.time(),
            "summary": str(summary_path),
            "member_roots": [str(root) for root in member_roots],
        },
    )
