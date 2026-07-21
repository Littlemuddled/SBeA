"""DeepLabCut/TensorFlow 旧版与新版 checkpoint 的一致性检查。"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any, Iterable


_SNAPSHOT_PATTERN = re.compile(r"snapshot-(\d+)$")


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def checkpoint_files(prefix: Path, *, require_meta: bool = False) -> list[Path]:
    """返回checkpoint实际文件。

    TensorFlow旧格式是一个没有``.index``的单文件（DLC的ResNet骨干即如此）；训练快照
    通常是``.index + .data-*``，并可附带推理图``.meta``。两种格式都必须被显式识别，
    不能因为找不到``.index``就错误改成随机初始化。
    """

    prefix = prefix.resolve()
    files: list[Path]
    if prefix.is_file():
        files = [prefix]
    else:
        index = Path(str(prefix) + ".index")
        data = sorted(prefix.parent.glob(prefix.name + ".data-*"))
        if not index.is_file() or not data:
            raise FileNotFoundError(
                f"Incomplete TensorFlow checkpoint {prefix}: index={index.is_file()}, data={data}"
            )
        files = [index, *data]
    meta = Path(str(prefix) + ".meta")
    if require_meta:
        if not meta.is_file():
            raise FileNotFoundError(f"TensorFlow checkpoint has no graph: {meta}")
        files.append(meta)
    elif meta.is_file():
        files.append(meta)
    return files


def snapshot_iteration(prefix: Path) -> int:
    """从``snapshot-N``解析训练步数，非法命名立即报错。"""

    match = _SNAPSHOT_PATTERN.fullmatch(prefix.name)
    if not match:
        raise ValueError(f"Not a numeric DLC snapshot prefix: {prefix}")
    return int(match.group(1))


def sorted_snapshot_prefixes(paths: Iterable[Path]) -> list[Path]:
    """把``snapshot-50000.index``等路径按数值而非字符串顺序排列。"""

    prefixes: dict[Path, int] = {}
    for path in paths:
        text = str(path)
        prefix = Path(text[: -len(".index")]) if text.endswith(".index") else path
        prefixes[prefix] = snapshot_iteration(prefix)
    return sorted(prefixes, key=lambda prefix: prefixes[prefix])


def checkpoint_provenance(prefix: Path, *, require_meta: bool = False) -> dict[str, Any]:
    """生成可写入训练摘要的大小和SHA-256证据。"""

    files = checkpoint_files(prefix, require_meta=require_meta)
    return {
        "prefix": str(prefix.resolve()),
        "format": "tensorflow_v1_single_file" if len(files) == 1 else "tensorflow_v2_sharded",
        "files": [
            {
                "path": str(path),
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
            for path in files
        ],
    }

