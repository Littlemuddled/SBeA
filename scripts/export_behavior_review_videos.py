#!/usr/bin/env python3
"""导出行为命名用的视频材料。

该脚本面向 SBeA Python 流程的行为聚类结果：

1. 读取 L2 行为切片和最终 consensus 聚类结果。
2. 从四路可视化视频中按切片起止帧裁剪片段。
3. 生成每个 L2 切片的 2x2 多视角视频。
4. 生成每个粗粒度行为簇的 montage 视频，方便人工命名。

脚本只读取已有结果并新增 review 目录，不覆盖官方数据和模型。
"""

from __future__ import annotations

import argparse
import csv
import html
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np


@dataclass(frozen=True)
class Segment:
    """一个 L2 行为切片及其最终粗粒度簇标签。"""

    module: int
    start_frame: int
    end_frame: int
    cluster: int
    embedding_x: float | None = None
    embedding_y: float | None = None

    @property
    def duration_frames(self) -> int:
        return max(0, self.end_frame - self.start_frame)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-root",
        type=Path,
        required=True,
        help="端到端运行输出目录，例如 /mnt/nas/.../official_vistr_rec11_internal_model_e2e_stable7_20260721",
    )
    parser.add_argument(
        "--clusters",
        type=Path,
        default=None,
        help="clusters.csv；默认读取 run-root/stages/behavior_consensus/clusters.csv",
    )
    parser.add_argument(
        "--videos",
        type=Path,
        nargs="+",
        default=None,
        help="四路输入视频或 overlay 视频；默认读取 run-root/stages/pose2d/visualizations/camera-*_pose_overlay.mp4",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="输出目录；默认写入 run-root/stages/behavior_review_videos",
    )
    parser.add_argument("--fps", type=float, default=None, help="输出 FPS；默认沿用第 1 路视频 FPS")
    parser.add_argument("--tile-width", type=int, default=640, help="每个视角缩放后的宽度")
    parser.add_argument("--tile-height", type=int, default=360, help="每个视角缩放后的高度")
    parser.add_argument(
        "--max-segments-per-cluster",
        type=int,
        default=0,
        help="每个簇 montage 最多纳入多少个切片；0 表示全部纳入",
    )
    parser.add_argument(
        "--codec",
        default="mp4v",
        help="OpenCV VideoWriter fourcc，默认 mp4v，兼容性优先",
    )
    return parser.parse_args()


def read_segments(path: Path) -> list[Segment]:
    segments: list[Segment] = []
    with path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        required = {"module", "start_frame", "end_frame", "cluster"}
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path} 缺少必要列: {sorted(missing)}")
        for row in reader:
            segments.append(
                Segment(
                    module=int(row["module"]),
                    start_frame=int(float(row["start_frame"])),
                    end_frame=int(float(row["end_frame"])),
                    cluster=int(row["cluster"]),
                    embedding_x=_maybe_float(row.get("embedding_x")),
                    embedding_y=_maybe_float(row.get("embedding_y")),
                )
            )
    if not segments:
        raise ValueError(f"{path} 没有任何行为切片")
    return segments


def _maybe_float(value: str | None) -> float | None:
    if value in (None, ""):
        return None
    return float(value)


def discover_videos(run_root: Path, user_videos: list[Path] | None) -> list[Path]:
    if user_videos:
        videos = user_videos
    else:
        video_dir = run_root / "stages" / "pose2d" / "visualizations"
        videos = sorted(video_dir.glob("camera-*_pose_overlay.mp4"))
    if not videos:
        raise FileNotFoundError("没有找到可用于导出行为片段的视频")
    for video in videos:
        if not video.exists():
            raise FileNotFoundError(video)
    return videos


def open_captures(videos: Iterable[Path]) -> tuple[list[cv2.VideoCapture], float, int]:
    captures: list[cv2.VideoCapture] = []
    fps = 0.0
    min_frames: int | None = None
    for video in videos:
        cap = cv2.VideoCapture(str(video))
        if not cap.isOpened():
            raise RuntimeError(f"无法打开视频: {video}")
        captures.append(cap)
        video_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        fps = fps or video_fps
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        min_frames = frame_count if min_frames is None else min(min_frames, frame_count)
    if not fps:
        fps = 30.0
    return captures, fps, int(min_frames or 0)


def make_grid(frames: list[np.ndarray], tile_size: tuple[int, int]) -> np.ndarray:
    tile_w, tile_h = tile_size
    tiles = []
    for idx, frame in enumerate(frames):
        resized = cv2.resize(frame, (tile_w, tile_h), interpolation=cv2.INTER_AREA)
        cv2.putText(
            resized,
            f"camera-{idx}",
            (14, 32),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.85,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        tiles.append(resized)
    while len(tiles) < 4:
        tiles.append(np.zeros((tile_h, tile_w, 3), dtype=np.uint8))
    top = np.hstack(tiles[:2])
    bottom = np.hstack(tiles[2:4])
    return np.vstack([top, bottom])


def draw_banner(frame: np.ndarray, text: str, color: tuple[int, int, int]) -> np.ndarray:
    out = frame.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 54), color, thickness=-1)
    cv2.putText(out, text, (18, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def read_grid_at(captures: list[cv2.VideoCapture], frame_idx: int, tile_size: tuple[int, int]) -> np.ndarray | None:
    frames: list[np.ndarray] = []
    for cap in captures:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, frame = cap.read()
        if not ok:
            return None
        frames.append(frame)
    return make_grid(frames, tile_size)


def write_segment_video(
    captures: list[cv2.VideoCapture],
    segment: Segment,
    output_path: Path,
    fps: float,
    tile_size: tuple[int, int],
    codec: str,
) -> int:
    width = tile_size[0] * 2
    height = tile_size[1] * 2
    writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*codec), fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"无法创建视频: {output_path}")
    written = 0
    for frame_idx in range(segment.start_frame, segment.end_frame):
        grid = read_grid_at(captures, frame_idx, tile_size)
        if grid is None:
            break
        label = (
            f"L2 module {segment.module:03d} | cluster {segment.cluster} | "
            f"frames {segment.start_frame}-{segment.end_frame - 1} | t={frame_idx}"
        )
        writer.write(draw_banner(grid, label, cluster_color(segment.cluster)))
        written += 1
    writer.release()
    return written


def write_cluster_montage(
    captures: list[cv2.VideoCapture],
    segments: list[Segment],
    output_path: Path,
    fps: float,
    tile_size: tuple[int, int],
    codec: str,
) -> int:
    width = tile_size[0] * 2
    height = tile_size[1] * 2
    writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*codec), fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"无法创建视频: {output_path}")
    written = 0
    for segment in segments:
        first = read_grid_at(captures, segment.start_frame, tile_size)
        if first is None:
            continue
        title = f"cluster {segment.cluster} | L2 module {segment.module:03d} | frames {segment.start_frame}-{segment.end_frame - 1}"
        title_frame = draw_banner(first, title, cluster_color(segment.cluster))
        # 每个切片前加半秒标题帧，人工浏览时更容易定位模块编号。
        for _ in range(max(1, int(round(fps * 0.5)))):
            writer.write(title_frame)
            written += 1
        for frame_idx in range(segment.start_frame, segment.end_frame):
            grid = read_grid_at(captures, frame_idx, tile_size)
            if grid is None:
                break
            writer.write(draw_banner(grid, title, cluster_color(segment.cluster)))
            written += 1
    writer.release()
    return written


def cluster_color(cluster: int) -> tuple[int, int, int]:
    palette = [
        (43, 92, 220),
        (38, 153, 86),
        (180, 95, 35),
        (130, 70, 180),
        (75, 150, 170),
        (170, 70, 110),
    ]
    return palette[cluster % len(palette)]


def write_index(
    output_dir: Path,
    segments: list[Segment],
    segment_rows: list[dict[str, object]],
    cluster_rows: list[dict[str, object]],
) -> None:
    csv_path = output_dir / "review_index.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "module",
            "cluster",
            "start_frame",
            "end_frame",
            "duration_frames",
            "segment_video",
            "cluster_montage",
            "suggested_behavior_name",
            "notes",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        cluster_video_by_id = {row["cluster"]: row["video"] for row in cluster_rows}
        for row in segment_rows:
            segment = row["segment"]
            assert isinstance(segment, Segment)
            writer.writerow(
                {
                    "module": segment.module,
                    "cluster": segment.cluster,
                    "start_frame": segment.start_frame,
                    "end_frame": segment.end_frame,
                    "duration_frames": segment.duration_frames,
                    "segment_video": row["video"],
                    "cluster_montage": cluster_video_by_id.get(segment.cluster, ""),
                    "suggested_behavior_name": "",
                    "notes": "",
                }
            )

    html_path = output_dir / "review_index.html"
    clusters = sorted({s.cluster for s in segments})
    lines = [
        "<!doctype html><html><head><meta charset='utf-8'>",
        "<title>SBeA behavior review</title>",
        "<style>body{font-family:Arial,sans-serif;margin:24px;} video{width:520px;max-width:100%;}"
        "table{border-collapse:collapse;}td,th{border:1px solid #ccc;padding:6px 8px;} "
        ".cluster{margin:20px 0 28px;}</style></head><body>",
        "<h1>SBeA behavior review</h1>",
        "<p>先看 3 个 cluster montage 给粗粒度行为命名，再按 86 个 L2 module 检查边界和异常片段。</p>",
        "<h2>Cluster montage</h2>",
    ]
    for row in cluster_rows:
        rel = Path(str(row["video"])).name
        lines.append(f"<div class='cluster'><h3>Cluster {row['cluster']} ({row['segments']} segments)</h3>")
        lines.append(f"<video controls src='{html.escape(rel)}'></video></div>")
    lines.append("<h2>L2 modules</h2><table><tr><th>module</th><th>cluster</th><th>frames</th><th>video</th><th>name</th><th>notes</th></tr>")
    for row in segment_rows:
        segment = row["segment"]
        assert isinstance(segment, Segment)
        rel = Path(str(row["video"])).name
        lines.append(
            "<tr>"
            f"<td>{segment.module}</td><td>{segment.cluster}</td>"
            f"<td>{segment.start_frame}-{segment.end_frame - 1}</td>"
            f"<td><a href='{html.escape(rel)}'>{html.escape(rel)}</a></td>"
            "<td></td><td></td></tr>"
        )
    lines.append("</table></body></html>")
    html_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    args = parse_args()
    run_root = args.run_root.resolve()
    clusters_path = args.clusters or run_root / "stages" / "behavior_consensus" / "clusters.csv"
    output_dir = args.output_dir or run_root / "stages" / "behavior_review_videos"
    output_dir.mkdir(parents=True, exist_ok=True)

    segments = read_segments(clusters_path)
    videos = discover_videos(run_root, args.videos)
    captures, detected_fps, min_frames = open_captures(videos)
    fps = args.fps or detected_fps
    tile_size = (args.tile_width, args.tile_height)

    try:
        max_end = max(s.end_frame for s in segments)
        if min_frames and max_end > min_frames:
            raise ValueError(f"行为切片最大结束帧 {max_end} 超过视频最短帧数 {min_frames}")

        segment_rows: list[dict[str, object]] = []
        for segment in segments:
            name = f"module_{segment.module:03d}_cluster_{segment.cluster}_f{segment.start_frame:04d}_{segment.end_frame - 1:04d}.mp4"
            out = output_dir / name
            written = write_segment_video(captures, segment, out, fps, tile_size, args.codec)
            if written != segment.duration_frames:
                raise RuntimeError(f"{out} 写入帧数 {written} 与切片长度 {segment.duration_frames} 不一致")
            segment_rows.append({"segment": segment, "video": str(out), "frames_written": written})

        cluster_rows: list[dict[str, object]] = []
        for cluster in sorted({s.cluster for s in segments}):
            cluster_segments = [s for s in segments if s.cluster == cluster]
            if args.max_segments_per_cluster > 0:
                cluster_segments = cluster_segments[: args.max_segments_per_cluster]
            out = output_dir / f"cluster_{cluster}_montage.mp4"
            written = write_cluster_montage(captures, cluster_segments, out, fps, tile_size, args.codec)
            cluster_rows.append(
                {
                    "cluster": cluster,
                    "segments": len(cluster_segments),
                    "video": str(out),
                    "frames_written": written,
                }
            )

        write_index(output_dir, segments, segment_rows, cluster_rows)
        summary = {
            "success": True,
            "run_root": str(run_root),
            "clusters_csv": str(clusters_path),
            "output_dir": str(output_dir),
            "input_videos": [str(v) for v in videos],
            "fps": fps,
            "module_count": len(segments),
            "cluster_count": len({s.cluster for s in segments}),
            "segment_videos": len(segment_rows),
            "cluster_montages": len(cluster_rows),
            "min_input_video_frames": min_frames,
        }
        (output_dir / "review_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(json.dumps(summary, indent=2))
    finally:
        for cap in captures:
            cap.release()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
