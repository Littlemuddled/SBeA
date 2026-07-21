#!/usr/bin/env python3
"""统一运行分割、姿态和身份模型的独立验证。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="model", required=True)

    coca = commands.add_parser("coca", help="验证 COCA 时序遮挡训练数据")
    coca.add_argument("--dataset-root", type=Path, required=True)
    coca.add_argument("--reference-root", type=Path)
    coca.add_argument("--output-root", type=Path, required=True)

    yolact = commands.add_parser("yolact", help="验证逐帧实例分割模型")
    yolact.add_argument("--checkpoint", type=Path, required=True)
    yolact.add_argument("--image-root", type=Path, required=True)
    yolact.add_argument("--annotation", type=Path, required=True)
    yolact.add_argument("--output-root", type=Path, required=True)
    yolact.add_argument("--device", default="cuda:0")
    yolact.add_argument("--threshold", type=float, default=0.05)
    yolact.add_argument("--maximum-detections", type=int, default=10)
    yolact.add_argument("--batch-size", type=int, default=8)
    yolact.add_argument("--montage-count", type=int, default=12)

    vistr = commands.add_parser("vistr", help="验证时序实例分割模型")
    vistr.add_argument("--checkpoint", type=Path, required=True)
    vistr.add_argument("--dataset-root", type=Path, required=True)
    vistr.add_argument("--split", choices=("valid", "test"), default="valid")
    vistr.add_argument("--output-root", type=Path, required=True)
    vistr.add_argument("--device", default="cuda:0")
    vistr.add_argument("--maximum-videos", type=int)
    vistr.add_argument("--maximum-frames", type=int)

    pose = commands.add_parser("pose", help="验证 DeepLabCut 姿态模型")
    pose.add_argument("--config", type=Path, required=True)
    pose.add_argument("--output-root", type=Path, required=True)
    pose.add_argument("--shuffle", type=int, default=1)
    pose.add_argument("--training-set-index", type=int, default=0)
    pose.add_argument("--gpu", type=int, default=0)
    pose.add_argument("--plot-all-labeled-images", action="store_true")

    reid = commands.add_parser("reid", help="验证身份识别模型")
    reid.add_argument("--checkpoint", type=Path, required=True)
    reid.add_argument("--manifest", type=Path, required=True)
    reid.add_argument("--output-root", type=Path, required=True)
    reid.add_argument("--device", default="cuda:0")
    reid.add_argument("--batch-size", type=int, default=64)
    reid.add_argument("--workers", type=int, default=8)
    reid.add_argument("--split", choices=("val", "test"), default="val")
    reid.add_argument(
        "--split-policy",
        default="independent sessions are separated between training and validation",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.model == "coca":
        from training.evaluation.coca import evaluate_coca_dataset

        result = evaluate_coca_dataset(
            dataset_root=args.dataset_root.resolve(),
            reference_root=(
                args.reference_root.resolve() if args.reference_root else None
            ),
            output_root=args.output_root.resolve(),
        )
    elif args.model == "yolact":
        from training.evaluation.yolact import evaluate_yolact

        result = evaluate_yolact(
            checkpoint=args.checkpoint.resolve(),
            image_root=args.image_root.resolve(),
            annotation=args.annotation.resolve(),
            output_root=args.output_root.resolve(),
            device_name=args.device,
            threshold=args.threshold,
            maximum_detections=args.maximum_detections,
            batch_size=args.batch_size,
            montage_count=args.montage_count,
        )
    elif args.model == "vistr":
        from training.evaluation.vistr import evaluate_vistr

        result = evaluate_vistr(
            checkpoint=args.checkpoint.resolve(),
            dataset_root=args.dataset_root.resolve(),
            split=args.split,
            output_root=args.output_root.resolve(),
            device_name=args.device,
            maximum_videos=args.maximum_videos,
            maximum_frames=args.maximum_frames,
        )
    elif args.model == "pose":
        from training.evaluation.dlc import evaluate_dlc

        result = evaluate_dlc(
            config=args.config.resolve(),
            output_root=args.output_root.resolve(),
            shuffle=args.shuffle,
            training_set_index=args.training_set_index,
            gpu=args.gpu,
            plot_all_labeled_images=args.plot_all_labeled_images,
        )
    else:
        from training.evaluation.reid import evaluate_reid

        result = evaluate_reid(
            checkpoint=args.checkpoint.resolve(),
            manifest=args.manifest.resolve(),
            output_root=args.output_root.resolve(),
            device_name=args.device,
            batch_size=args.batch_size,
            workers=args.workers,
            split=args.split,
            split_policy=args.split_policy,
        )
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
