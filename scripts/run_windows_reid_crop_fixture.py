#!/usr/bin/env python3
"""Run one released Windows crop worker without its unsafe batch executor."""

from __future__ import annotations

import argparse
import builtins
import sys
from pathlib import Path

from inspect_windows_reid_pyd import load_extension


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--record", required=True)
    parser.add_argument("--camera-count", type=int, default=1)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--mode", choices=("whole", "part", "part_single", "part_multi_seg"), default="whole")
    parser.add_argument("--parts", default="body,left_ear,right_ear")
    parser.add_argument("--part-sizes", default="30")
    parser.add_argument("--trace-locals", action="store_true")
    parser.add_argument("--trace-files", action="store_true")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "train").mkdir(exist_ok=True)
    (args.output_dir / "val").mkdir(exist_ok=True)
    module = load_extension(args.repo)
    if args.trace_files:
        original_glob = module.glob.glob
        original_listdir = module.os.listdir
        original_csv_reader = module.csv.reader
        original_open = builtins.open

        def traced_glob(pattern, *values, **keywords):
            result = original_glob(pattern, *values, **keywords)
            print(f"TRACE_GLOB pattern={pattern!r} result={result!r}", flush=True)
            return result

        class TraceName(str):
            def __contains__(self, item):
                result = super().__contains__(item)
                print(f"TRACE_NAME contains value={str(self)!r} item={item!r} result={result!r}", flush=True)
                return result

            def split(self, separator=None, maxsplit=-1):
                result = super().split(separator, maxsplit)
                print(f"TRACE_NAME split value={str(self)!r} sep={separator!r} result={result!r}", flush=True)
                return result

            def find(self, sub, *values):
                result = super().find(sub, *values)
                print(f"TRACE_NAME find value={str(self)!r} sub={sub!r} result={result!r}", flush=True)
                return result

            def endswith(self, suffix, *values):
                result = super().endswith(suffix, *values)
                print(f"TRACE_NAME endswith value={str(self)!r} suffix={suffix!r} result={result!r}", flush=True)
                return result

            def startswith(self, prefix, *values):
                result = super().startswith(prefix, *values)
                print(f"TRACE_NAME startswith value={str(self)!r} prefix={prefix!r} result={result!r}", flush=True)
                return result

        def traced_listdir(path):
            result = [TraceName(value) for value in original_listdir(path)]
            print(f"TRACE_LISTDIR path={path!r} result={result!r}", flush=True)
            return result

        def traced_csv_reader(source, *values, **keywords):
            print(f"TRACE_CSV_READER source={getattr(source, 'name', source)!r}", flush=True)
            return original_csv_reader(source, *values, **keywords)

        def traced_open(file, *values, **keywords):
            print(f"TRACE_OPEN file={file!r} args={values!r} kwargs={keywords!r}", flush=True)
            return original_open(file, *values, **keywords)

        module.glob.glob = traced_glob
        module.os.listdir = traced_listdir
        module.csv.reader = traced_csv_reader
        builtins.open = traced_open
    if args.trace_locals:
        def trace(frame, event, argument):
            if "create_id_dataset.py" in frame.f_code.co_filename and event == "exception":
                safe = {}
                for key, value in frame.f_locals.items():
                    try:
                        rendered = repr(value)
                    except Exception:
                        rendered = f"<{type(value).__name__}>"
                    safe[key] = rendered[:500]
                print(f"TRACE_EXCEPTION line={frame.f_lineno} locals={safe}")
            return trace

        sys.settrace(trace)
    common = [
        args.record,
        args.camera_count,
        str(args.input_dir),
        str(args.output_dir),
        (args.image_size, args.image_size),
    ]
    try:
        if args.mode == "whole":
            module.single_img_extract(common)
        else:
            parts = [value.strip() for value in args.parts.split(",") if value.strip()]
            sizes = [int(value) for value in args.part_sizes.split(",")]
            if len(sizes) not in {1, len(parts)}:
                raise ValueError("part-sizes must be one shared size or one value per part")
            configured_size: int | list[int] = sizes[0] if len(sizes) == 1 else sizes
            function = {
                "part": module.single_img_extract_part,
                "part_single": module.single_img_extract_part_single,
                "part_multi_seg": module.single_img_extract_part_multi_seg,
            }[args.mode]
            function(common + [parts, configured_size])
    except Exception as error:
        if args.trace_locals:
            traceback_node = error.__traceback__
            while traceback_node is not None:
                frame = traceback_node.tb_frame
                safe = {}
                for key, value in frame.f_locals.items():
                    try:
                        rendered = repr(value)
                    except Exception:
                        rendered = f"<{type(value).__name__}>"
                    safe[key] = rendered[:2000]
                print(
                    f"TRACEBACK_LOCALS file={frame.f_code.co_filename!r} "
                    f"line={traceback_node.tb_lineno} locals={safe}",
                    flush=True,
                )
                traceback_node = traceback_node.tb_next
        raise
    files = sorted(args.output_dir.rglob("*.jpg"))
    if not files:
        raise RuntimeError("Official crop worker returned without writing JPG output")
    print(f"crop_count={len(files)} first={files[0]} last={files[-1]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
