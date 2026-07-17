#!/usr/bin/env python3
"""Capture parameter lists built by the released Windows ReID dataset helper."""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
import traceback
from pathlib import Path

import cv2
import numpy as np

from inspect_windows_reid_pyd import load_extension


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--calibration", type=Path)
    args = parser.parse_args()
    module = load_extension(args.repo)
    with tempfile.TemporaryDirectory(prefix="sbea-reid-pyd-") as temporary:
        root = Path(temporary)
        videos = root / "videos"
        video_dataset = videos / "probe"
        video_dataset.mkdir(parents=True)
        if args.calibration:
            shutil.copyfile(args.calibration, videos / "rec1-A1-20220803-caliParas.mat")
        workspace = root / "workspace"
        for split in ("train", "val"):
            (workspace / "datasets" / "id_images" / split).mkdir(parents=True)
        stem = "rec1-A1-20220803-camera-1"
        video = videos / f"{stem}.avi"
        writer = cv2.VideoWriter(
            str(video), cv2.VideoWriter_fourcc(*"MJPG"), 30.0, (96, 64)
        )
        frame = np.zeros((64, 96, 3), dtype=np.uint8)
        frame[15:50, 25:75] = (70, 120, 180)
        for _ in range(120):
            writer.write(frame)
        writer.release()
        mask = np.zeros((64, 96), dtype=np.uint8)
        mask[15:50, 25:75] = 1
        encoded = module.mask_util.encode(np.asfortranarray(mask))
        encoded["counts"] = encoded["counts"].decode("ascii")
        payload = {"annotations": [{"segmentations": [[encoded] for _ in range(120)]}]}
        (videos / f"{stem}-correctedresult.json").write_text(json.dumps(payload))
        second_stem = "rec2-A2-20220803-camera-1"
        shutil.copyfile(video, videos / f"{second_stem}.avi")
        (videos / f"{second_stem}-correctedresult.json").write_text(json.dumps(payload))

        captured = []
        original_get_files = module.get_files

        def debug_get_files(path, fileformat):
            result = original_get_files(path, fileformat)
            print("GET_FILES", repr(path), repr(fileformat), repr(result))
            return result

        module.get_files = debug_get_files

        def capture(parameters):
            captured.append(parameters)
            print("CAPTURE", repr(parameters))

        module.single_img_extract_part = capture
        module.single_img_extract_part_multi_seg = capture
        module.single_img_extract_part_single = capture
        module.single_img_extract = capture
        module.multiprocessing.cpu_count = lambda: 1

        class InlineExecutor:
            def __init__(self, *args, **kwargs):
                print("INLINE_EXECUTOR_INIT", args, kwargs)

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def map(self, function, iterable):
                values = list(iterable)
                print("INLINE_EXECUTOR_MAP", function, "items", len(values))
                return [function(value) for value in values]

        module.ThreadPoolExecutor = InlineExecutor
        config = {
            "select_body": ["body", "left_ear", "right_ear"],
            "box_size": 30,
            "mode": "multi",
            "seg": True,
            "VALID_RATIO": 0.8,
        }
        calls = [
            ("whole", module.create_id_dataset_batch, (workspace, videos, "probe")),
            ("part", module.create_id_dataset_part_batch, (workspace, videos, config, "probe")),
            ("part_seg", module.create_id_dataset_part_seg_batch, (workspace, videos, config, "probe")),
            ("part_single", module.create_id_dataset_part_single_batch, (workspace, videos, config)),
        ]
        for name, function, parameters in calls:
            print("CALL", name)
            try:
                function(*map(str, parameters[:2]), *parameters[2:])
            except Exception as error:
                print("ERROR", name, type(error).__name__, str(error))
                traceback.print_exc(limit=3)
        print("CAPTURE_COUNT", len(captured))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
