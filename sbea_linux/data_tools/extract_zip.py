"""安全、可恢复地解包包含 Deflate64 成员的官方 SBeA ZIP。

Python 标准 ``zipfile`` 可以读取中央目录，却不能解压 method 9。这里直接读取每个
成员的压缩数据并按 method 0/8/9/93 解码；所有成员都检查原始大小和 CRC。文件先写
到带进程号的临时路径，验证后才原子改名，不覆盖已经存在且通过校验的文件。
"""

from __future__ import annotations

import argparse
import binascii
import json
import os
import stat
import struct
import time
import zlib
from collections import Counter
from pathlib import Path, PurePosixPath
from typing import BinaryIO, Iterable
from zipfile import ZipFile, ZipInfo


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--list-only", action="store_true")
    parser.add_argument("--progress-members", type=int, default=250)
    return parser.parse_args(argv)


def safe_relative_path(name: str) -> Path:
    """拒绝绝对路径、反斜杠和父目录跳转，防止ZIP路径穿越。"""

    if "\\" in name:
        raise RuntimeError(f"ZIP member uses a backslash path: {name!r}")
    pure = PurePosixPath(name)
    if pure.is_absolute() or ".." in pure.parts or not pure.parts:
        raise RuntimeError(f"Unsafe ZIP member path: {name!r}")
    return Path(*pure.parts)


def validate_member_type(info: ZipInfo) -> None:
    """不还原符号链接或设备文件，只接受目录和普通文件。"""

    unix_mode = (info.external_attr >> 16) & 0xFFFF
    file_type = stat.S_IFMT(unix_mode)
    if file_type not in (0, stat.S_IFREG, stat.S_IFDIR):
        raise RuntimeError(f"Unsupported special ZIP member: {info.filename}")


def compressed_data_offset(archive: BinaryIO, info: ZipInfo) -> int:
    """读取本地文件头并返回原始压缩流起点。"""

    archive.seek(info.header_offset)
    header = archive.read(30)
    if len(header) != 30:
        raise RuntimeError(f"Truncated local header: {info.filename}")
    fields = struct.unpack("<4s5H3L2H", header)
    if fields[0] != b"PK\x03\x04":
        raise RuntimeError(f"Invalid local header signature: {info.filename}")
    return info.header_offset + 30 + fields[-2] + fields[-1]


def compressed_chunks(
    archive: BinaryIO,
    offset: int,
    compressed_size: int,
    chunk_size: int = 8 * 1024 * 1024,
) -> Iterable[bytes]:
    archive.seek(offset)
    remaining = compressed_size
    while remaining:
        chunk = archive.read(min(chunk_size, remaining))
        if not chunk:
            raise RuntimeError("Archive ended inside a compressed member")
        remaining -= len(chunk)
        yield chunk


def decoded_chunks(method: int, chunks: Iterable[bytes]) -> Iterable[bytes]:
    """按ZIP压缩方法增量解码，避免把大型视频一次读入内存。"""

    if method == 0:
        yield from chunks
        return
    if method == 8:
        decoder = zlib.decompressobj(-15)
        for chunk in chunks:
            output = decoder.decompress(chunk)
            if output:
                yield output
        output = decoder.flush()
        if output:
            yield output
        if not decoder.eof:
            raise RuntimeError("Truncated Deflate stream")
        return
    if method == 9:
        import inflate64

        decoder = inflate64.Inflater()
        for chunk in chunks:
            output = decoder.inflate(chunk)
            if output:
                yield output
        if not decoder.eof:
            raise RuntimeError("Truncated Deflate64 stream")
        return
    if method == 93:
        import zstandard

        decoder = zstandard.ZstdDecompressor().decompressobj()
        for chunk in chunks:
            output = decoder.decompress(chunk)
            if output:
                yield output
        output = decoder.flush()
        if output:
            yield output
        if not decoder.eof:
            raise RuntimeError("Truncated Zstandard stream")
        return
    raise RuntimeError(f"Unsupported ZIP compression method: {method}")


def crc_and_size(path: Path) -> tuple[int, int]:
    crc = 0
    size = 0
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            crc = binascii.crc32(chunk, crc)
            size += len(chunk)
    return crc & 0xFFFFFFFF, size


def verify_existing(path: Path, info: ZipInfo) -> bool:
    if not path.is_file() or path.stat().st_size != info.file_size:
        return False
    crc, size = crc_and_size(path)
    if size != info.file_size or crc != info.CRC:
        raise RuntimeError(
            f"Existing output fails CRC; refusing to overwrite: {path}"
        )
    return True


def extract_member(archive: BinaryIO, info: ZipInfo, target: Path) -> None:
    """解码一个成员，检查大小/CRC，然后在同目录原子提交。"""

    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.part.{os.getpid()}")
    if temporary.exists():
        raise RuntimeError(f"Extraction temporary already exists: {temporary}")
    offset = compressed_data_offset(archive, info)
    crc = 0
    size = 0
    try:
        with temporary.open("xb") as output:
            encoded = compressed_chunks(archive, offset, info.compress_size)
            for chunk in decoded_chunks(info.compress_type, encoded):
                written = output.write(chunk)
                if written != len(chunk):
                    raise OSError(f"Short write: {written} != {len(chunk)}")
                crc = binascii.crc32(chunk, crc)
                size += len(chunk)
        crc &= 0xFFFFFFFF
        if size != info.file_size or crc != info.CRC:
            raise RuntimeError(
                f"Member verification failed for {info.filename}: "
                f"size={size}/{info.file_size}, crc={crc:08x}/{info.CRC:08x}"
            )
        if target.exists():
            raise RuntimeError(f"Target appeared during extraction: {target}")
        temporary.replace(target)
    except Exception:
        # 失败临时文件保留作为诊断证据；下次使用新的PID，不覆盖它。
        raise


def build_inventory(infos: list[ZipInfo]) -> dict[str, object]:
    extension_counts: Counter[str] = Counter()
    extension_bytes: Counter[str] = Counter()
    top_level_counts: Counter[str] = Counter()
    top_level_bytes: Counter[str] = Counter()
    methods: Counter[int] = Counter()
    members = []
    for info in infos:
        relative = safe_relative_path(info.filename)
        validate_member_type(info)
        extension = relative.suffix.lower() or "<none>"
        top = relative.parts[0]
        if not info.is_dir():
            extension_counts[extension] += 1
            extension_bytes[extension] += info.file_size
            top_level_counts[top] += 1
            top_level_bytes[top] += info.file_size
            methods[info.compress_type] += 1
        members.append(
            {
                "name": info.filename,
                "directory": info.is_dir(),
                "size_bytes": info.file_size,
                "compressed_bytes": info.compress_size,
                "compression_method": info.compress_type,
                "crc32": f"{info.CRC:08x}",
            }
        )
    return {
        "member_count": len(infos),
        "file_count": sum(not info.is_dir() for info in infos),
        "uncompressed_bytes": sum(info.file_size for info in infos),
        "compressed_member_bytes": sum(info.compress_size for info in infos),
        "compression_methods": {str(key): value for key, value in sorted(methods.items())},
        "extension_counts": dict(extension_counts.most_common()),
        "extension_bytes": dict(extension_bytes.most_common()),
        "top_level_counts": dict(top_level_counts.most_common()),
        "top_level_bytes": dict(top_level_bytes.most_common()),
        "members": members,
    }


def atomic_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.archive.is_file() or args.archive.stat().st_size == 0:
        raise FileNotFoundError(f"Missing non-empty archive: {args.archive}")
    if args.progress_members < 1:
        raise ValueError("progress-members must be positive")

    started = time.time()
    with ZipFile(args.archive) as zip_file:
        infos = zip_file.infolist()
    inventory = build_inventory(infos)
    inventory.update(
        {
            "success": True,
            "archive": str(args.archive),
            "output_dir": str(args.output_dir),
            "list_only": args.list_only,
        }
    )
    atomic_json(args.manifest, inventory)
    print(json.dumps({key: inventory[key] for key in (
        "success", "member_count", "file_count", "uncompressed_bytes",
        "compression_methods",
    )}), flush=True)
    if args.list_only:
        return 0

    extracted = 0
    resumed = 0
    directories = 0
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with args.archive.open("rb") as archive:
        for index, info in enumerate(infos, start=1):
            relative = safe_relative_path(info.filename)
            target = args.output_dir / relative
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                directories += 1
                continue
            if verify_existing(target, info):
                resumed += 1
            else:
                extract_member(archive, info, target)
                extracted += 1
            if index % args.progress_members == 0:
                print(
                    json.dumps(
                        {
                            "event": "progress",
                            "members_processed": index,
                            "members_total": len(infos),
                            "extracted": extracted,
                            "resumed": resumed,
                            "elapsed_seconds": time.time() - started,
                        }
                    ),
                    flush=True,
                )

    inventory.update(
        {
            "extraction_success": True,
            "extracted_file_count": extracted,
            "resumed_file_count": resumed,
            "directory_count": directories,
            "elapsed_seconds": time.time() - started,
        }
    )
    atomic_json(args.manifest, inventory)
    print(json.dumps({key: inventory[key] for key in (
        "extraction_success", "extracted_file_count", "resumed_file_count",
        "directory_count", "elapsed_seconds",
    )}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
