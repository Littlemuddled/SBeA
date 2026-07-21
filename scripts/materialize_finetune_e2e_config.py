#!/usr/bin/env python3
"""从已验证模板生成 VisTR 微调掩膜 + DLC 新姿态的独立 E2E 配置。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--template", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--project-name", required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--segmentation-root", type=Path, required=True)
    parser.add_argument("--pose-root", type=Path, required=True)
    parser.add_argument("--segmentation-checkpoint", type=Path, required=True)
    parser.add_argument("--pose-checkpoint", type=Path, required=True)
    parser.add_argument(
        "--identity-checkpoint",
        type=Path,
        help="可选的EfficientNet身份checkpoint；未传入时保留模板中的身份模型",
    )
    parser.add_argument(
        "--internal-inference",
        action="store_true",
        help="让pipeline内部调用VisTR/DLC生成分割和姿态，而不是读取外部stage目录",
    )
    parser.add_argument("--output-stem", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.output.exists() and not args.force:
        raise FileExistsError(f"配置已存在，使用 --force 才覆盖: {args.output}")
    payload = yaml.safe_load(args.template.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("模板 YAML 顶层必须是对象")
    payload["project"] = {
        "name": args.project_name,
        "output_dir": str(args.output_root),
        "cache_dir": str(args.cache_root),
        "resume": True,
    }
    # 默认复用已经逐帧审计过的分割/DLC，便于断点续跑；internal-inference模式则
    # 清空两个外部根目录，由pipeline自己生成stages/segmentation和stages/pose2d。
    if args.internal_inference:
        payload["pipeline"]["stages"] = [
            "preflight",
            "sync_check",
            "segmentation",
            "pose2d",
            "reconstruction",
            "identity",
            "quality_report",
            "social_features",
            "behavior_l1",
            "behavior_l2_init",
            "behavior_l2_aca",
            "behavior_map",
            "behavior_consensus",
        ]
        payload["inputs"]["segmentation_root"] = None
        payload["inputs"]["pose_root"] = None
        payload["quality"]["pose_root"] = None
    else:
        payload["pipeline"]["stages"] = [
            "preflight",
            "sync_check",
            "reconstruction",
            "identity",
            "quality_report",
            "social_features",
            "behavior_l1",
            "behavior_l2_init",
            "behavior_l2_aca",
            "behavior_map",
            "behavior_consensus",
        ]
        payload["inputs"]["segmentation_root"] = str(args.segmentation_root)
        payload["inputs"]["pose_root"] = str(args.pose_root)
    payload["inputs"]["reconstruction_npz"] = None
    payload["dataset"]["output_stem"] = args.output_stem
    payload["models"]["segmentation"] = {
        "backend": "vistr_external_finetuned",
        "checkpoint": str(args.segmentation_checkpoint),
    }
    payload["models"]["pose"] = {
        "backend": "deeplabcut_tensorflow",
        "checkpoint_prefix": str(args.pose_checkpoint),
    }
    if args.identity_checkpoint is not None:
        payload["models"]["identity"] = {
            "backend": "efficientnet_b4",
            "checkpoint": str(args.identity_checkpoint),
        }
    payload["inference"]["device"] = args.device
    payload["quality"]["pose_root"] = str(args.pose_root)
    payload["quality"]["fail_on_threshold"] = True
    payload["visualization"]["enabled"] = True
    payload["visualization"]["required"] = True
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(yaml.safe_dump(payload, sort_keys=False, allow_unicode=True), encoding="utf-8")
    manifest = {
        "template": str(args.template),
        "output": str(args.output),
        "project": payload["project"],
        "inputs": payload["inputs"],
        "models": payload["models"],
        "stages": payload["pipeline"]["stages"],
    }
    manifest_path = args.output.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
