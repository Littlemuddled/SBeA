"""比较旧公开ReID裁剪与从相同源视频重新生成的独立副本。"""

from __future__ import annotations

import hashlib
import json
import os
import stat
from pathlib import Path
from typing import Any

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def audit_rebuilt_reid_crops(
    *,
    old_root: Path,
    rebuilt_root: Path,
    output_root: Path,
    expected_inventory_count: int = 9000,
) -> dict[str, Any]:
    """逐个相对路径比较；旧mode=000项只记不可读，绝不修改权限。"""

    old_root = old_root.resolve()
    rebuilt_root = rebuilt_root.resolve()
    output_root = output_root.resolve()
    old_paths = sorted((old_root / "train").glob("*/*.jpg"))
    rebuilt_paths = sorted((rebuilt_root / "train").glob("*/*.jpg"))
    old_relative = {path.relative_to(old_root / "train"): path for path in old_paths}
    rebuilt_relative = {
        path.relative_to(rebuilt_root / "train"): path for path in rebuilt_paths
    }
    if (
        len(old_paths) != expected_inventory_count
        or set(old_relative) != set(rebuilt_relative)
    ):
        raise RuntimeError(
            f"新旧ReID裁剪清单不是同一{expected_inventory_count}个相对路径"
        )
    unreadable_old = exact_bytes = exact_pixels = mismatched = 0
    for index, relative in enumerate(sorted(old_relative), start=1):
        old = old_relative[relative]
        rebuilt = rebuilt_relative[relative]
        if (
            not rebuilt.is_file()
            or stat.S_IMODE(rebuilt.stat().st_mode) & 0o444 == 0
        ):
            raise RuntimeError(f"重建ReID裁剪不可读: {rebuilt}")
        if stat.S_IMODE(old.stat().st_mode) & 0o444 == 0:
            unreadable_old += 1
            continue
        if old.stat().st_size == rebuilt.stat().st_size and _sha256(old) == _sha256(rebuilt):
            exact_bytes += 1
            continue
        old_image = cv2.imread(str(old), cv2.IMREAD_COLOR)
        rebuilt_image = cv2.imread(str(rebuilt), cv2.IMREAD_COLOR)
        if (
            old_image is not None
            and rebuilt_image is not None
            and old_image.shape == rebuilt_image.shape
            and np.array_equal(old_image, rebuilt_image)
        ):
            exact_pixels += 1
        else:
            mismatched += 1
        if index % 3000 == 0:
            print(
                f"reid_rebuild_compared={index}/{expected_inventory_count}",
                flush=True,
            )
    readable_old = len(old_paths) - unreadable_old
    if mismatched or exact_bytes + exact_pixels != readable_old:
        raise RuntimeError(
            f"可读旧ReID裁剪与重建版本不一致: mismatched={mismatched}"
        )
    output_root.mkdir(parents=True, exist_ok=True)
    chart = output_root / "reid_rebuild_comparison.png"
    figure, axis = plt.subplots(figsize=(10, 6), constrained_layout=True)
    names = ["exact bytes", "exact decoded pixels", "old mode=000", "mismatch"]
    values = [exact_bytes, exact_pixels, unreadable_old, mismatched]
    axis.bar(names, values, color=["#2f7d65", "#4c78a8", "#d49a2a", "#b43c3c"])
    axis.set(title="Rebuilt 50cm ReID crops vs retained old directory", ylabel="files")
    for index, value in enumerate(values):
        axis.text(index, value, str(value), ha="center", va="bottom")
    figure.savefig(chart, dpi=170)
    plt.close(figure)
    image = cv2.imread(str(chart), cv2.IMREAD_COLOR)
    if image is None or image.size == 0 or float(image.std()) <= 1:
        raise RuntimeError("ReID重建比较图无法解码")
    result = {
        "success": True,
        "old_root": str(old_root),
        "rebuilt_root": str(rebuilt_root),
        "inventory_count": len(old_paths),
        "old_readable_count": readable_old,
        "old_unreadable_mode000_count": unreadable_old,
        "exact_byte_count": exact_bytes,
        "exact_decoded_pixel_count": exact_pixels,
        "mismatch_count": mismatched,
        "old_files_modified": False,
        "comparison_chart": str(chart),
        "output_files": [str(chart)],
    }
    output = output_root / "reid_rebuild_comparison.json"
    temporary = output.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, output)
    return result
