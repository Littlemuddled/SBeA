#!/usr/bin/env python3
"""Load the released Windows CPython 3.9 ReID helpers for forensic inspection."""

from __future__ import annotations

import argparse
import importlib.util
import inspect
import sys
import traceback
import types
from pathlib import Path


def load_extension(repo: Path):
    root = repo / "SBeA_tracker" / "SBeA-Windows-main" / "SocialBehaviorAtlas"
    paths = {
        "SocialBehaviorAtlas": root,
        "SocialBehaviorAtlas.train_utils": root / "train_utils",
        "SocialBehaviorAtlas.train_utils.vistr": root / "train_utils" / "vistr",
    }
    for name, path in paths.items():
        module = types.ModuleType(name)
        module.__path__ = [str(path)]
        sys.modules[name] = module
    name = "SocialBehaviorAtlas.train_utils.create_id_dataset"
    path = root / "train_utils" / "create_id_dataset.pyd"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load extension spec: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--probe-empty", action="store_true")
    parser.add_argument("--probe-lengths", type=int, default=0)
    parser.add_argument("--trace-parameter-indices", action="store_true")
    parser.add_argument("--probe-string-values", action="store_true")
    args = parser.parse_args()
    module = load_extension(args.repo)
    names = [
        "create_id_dataset",
        "create_id_dataset_batch",
        "create_id_dataset_part_batch",
        "create_id_dataset_part_seg_batch",
        "create_id_dataset_part_single_batch",
        "single_img_extract",
        "single_img_extract_part",
        "single_img_extract_part_multi_seg",
        "single_img_extract_part_single",
        "hisEqulColor",
        "rle2mask",
    ]
    for name in names:
        function = getattr(module, name)
        print(f"{name}{inspect.signature(function)} doc={function.__doc__!r}")
        if args.probe_empty and name.startswith("single_img_extract"):
            try:
                function([])
            except Exception as error:
                print(f"  empty_probe={type(error).__name__}: {error}")
                traceback.print_exc(limit=2)
        if args.probe_lengths and name.startswith("single_img_extract"):
            for length in range(1, args.probe_lengths + 1):
                try:
                    function([None] * length)
                    result = "success"
                except Exception as error:
                    result = f"{type(error).__name__}: {error}"
                print(f"  length={length}: {result}")
        if args.trace_parameter_indices and name.startswith("single_img_extract"):
            class LoggingParameters:
                def __getitem__(self, key):
                    print(f"  parameter_access={key!r}")
                    return None

            try:
                function(LoggingParameters())
            except Exception as error:
                print(f"  trace_result={type(error).__name__}: {error}")
        if args.probe_string_values and name.startswith("single_img_extract"):
            try:
                function([f"PARAM_{index}" for index in range(7)])
            except Exception as error:
                print(f"  string_probe={type(error).__name__}: {error}")
                traceback.print_exc(limit=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
