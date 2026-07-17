#!/usr/bin/env python3
"""Call only the released Windows ``predict_single_thread`` crop worker."""

from __future__ import annotations

import argparse
import importlib.util
import pickle
import sys
import types
from pathlib import Path


def load_extension(repo: Path):
    root = repo / "SBeA_tracker" / "SBeA-Windows-main" / "SocialBehaviorAtlas"
    for name, path in {
        "SocialBehaviorAtlas": root,
        "SocialBehaviorAtlas.train_utils": root / "train_utils",
        "SocialBehaviorAtlas.train_utils.vistr": root / "train_utils" / "vistr",
    }.items():
        package = types.ModuleType(name)
        package.__path__ = [str(path)]
        sys.modules[name] = package

    class Dummy:
        def __init__(self, *args, **kwargs):
            pass

        def __call__(self, *args, **kwargs):
            return self

        def __getattr__(self, name):
            return self

    train_id = types.ModuleType("SocialBehaviorAtlas.train_utils.train_id")
    train_id.__getattr__ = lambda name: Dummy
    sys.modules[train_id.__name__] = train_id
    name = "SocialBehaviorAtlas.predict_id"
    path = root / "predict_id.pyd"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load extension: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--record", required=True)
    parser.add_argument("--classes", default="A1,A10,A2,A3,A4,A5,A6,A7,A8,A9")
    parser.add_argument("--mouse-count", type=int, default=2)
    parser.add_argument("--camera-count", type=int, default=4)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--trace-locals", action="store_true")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    module = load_extension(args.repo)
    default_config = {
        "seed": 1234,
        "pretrained_size": args.image_size,
        "pretrained_means": [0.485, 0.456, 0.406],
        "pretrained_stds": [0.229, 0.224, 0.225],
        "model": "efficientnet-b4",
        "select_body": ["body", "left_ear", "right_ear"],
        "box_size": 30,
        "mode": "multi",
        "seg": True,
    }
    parameters = [
        args.record,
        [value.strip() for value in args.classes.split(",") if value.strip()],
        args.mouse_count,
        args.camera_count,
        str(args.input_dir),
        str(args.output_dir),
        default_config,
        (args.image_size, args.image_size),
    ]
    try:
        result = module.predict_single_thread(parameters)
    except Exception as error:
        if args.trace_locals:
            node = error.__traceback__
            while node is not None:
                frame = node.tb_frame
                rendered = {}
                for key, value in frame.f_locals.items():
                    try:
                        rendered[key] = repr(value)[:2000]
                    except Exception:
                        rendered[key] = f"<{type(value).__name__}>"
                print(
                    f"TRACEBACK_LOCALS file={frame.f_code.co_filename!r} "
                    f"line={node.tb_lineno} locals={rendered}",
                    flush=True,
                )
                node = node.tb_next
        raise
    result_path = args.output_dir / "predict_single_thread_result.pkl"
    result_path.write_bytes(pickle.dumps(result, protocol=pickle.HIGHEST_PROTOCOL))
    files = sorted(path for path in args.output_dir.rglob("*") if path.is_file())
    details = []
    if isinstance(result, (list, tuple)):
        for index, value in enumerate(result):
            details.append(
                {
                    "index": index,
                    "type": type(value).__name__,
                    "shape": getattr(value, "shape", None),
                    "length": len(value) if hasattr(value, "__len__") else None,
                }
            )
    print(
        f"result_type={type(result).__name__} result_details={details!r} "
        f"file_count={len(files)} result_pickle={result_path}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
