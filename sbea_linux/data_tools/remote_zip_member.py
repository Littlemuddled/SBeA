"""通过 HTTP Range 安全提取远端 ZIP 的单个成员（含 Deflate64）。"""

from __future__ import annotations

import argparse
import binascii
import os
import struct
from pathlib import Path
from typing import Iterable

import requests
from remotezip import RemoteZip

from sbea_linux.data_tools.extract_zip import decoded_chunks


HEADERS = {"User-Agent": "Mozilla/5.0", "Accept-Encoding": "identity"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True)
    parser.add_argument("--member", required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def _range_bytes(url: str, start: int, stop_inclusive: int) -> bytes:
    response = requests.get(
        url,
        headers={**HEADERS, "Range": f"bytes={start}-{stop_inclusive}"},
        timeout=(30, 120),
    )
    response.raise_for_status()
    if response.status_code != 206:
        raise RuntimeError(f"Range request returned HTTP {response.status_code}")
    expected = stop_inclusive - start + 1
    if len(response.content) != expected:
        raise RuntimeError(
            f"Range response length {len(response.content)} != {expected}"
        )
    return response.content


def _compressed_stream(
    url: str, start: int, compressed_size: int
) -> Iterable[bytes]:
    response = requests.get(
        url,
        headers={
            **HEADERS,
            "Range": f"bytes={start}-{start + compressed_size - 1}",
        },
        stream=True,
        timeout=(30, 300),
    )
    response.raise_for_status()
    if response.status_code != 206:
        raise RuntimeError(f"Range request returned HTTP {response.status_code}")
    received = 0
    for chunk in response.iter_content(8 * 1024 * 1024):
        if chunk:
            received += len(chunk)
            if received > compressed_size:
                raise RuntimeError("Remote member response exceeds compressed size")
            yield chunk
    if received != compressed_size:
        raise RuntimeError(f"Compressed bytes {received} != {compressed_size}")


def extract_remote_member(url: str, member: str, output: Path) -> dict[str, object]:
    """提取并校验一个成员，失败时绝不提交最终文件。"""
    with RemoteZip(url, headers=HEADERS) as archive:
        try:
            info = archive.getinfo(member)
        except KeyError as error:
            raise FileNotFoundError(f"ZIP member does not exist: {member}") from error
    local_header = _range_bytes(url, info.header_offset, info.header_offset + 29)
    fields = struct.unpack("<4s5H3L2H", local_header)
    if fields[0] != b"PK\x03\x04":
        raise RuntimeError(f"Invalid local header for {member}")
    data_offset = info.header_offset + 30 + fields[-2] + fields[-1]
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.part.{os.getpid()}")
    crc = size = 0
    with temporary.open("xb") as handle:
        compressed = _compressed_stream(url, data_offset, info.compress_size)
        for chunk in decoded_chunks(info.compress_type, compressed):
            handle.write(chunk)
            crc = binascii.crc32(chunk, crc)
            size += len(chunk)
    crc &= 0xFFFFFFFF
    if size != info.file_size or crc != info.CRC:
        raise RuntimeError(
            f"Remote member verification failed: size={size}/{info.file_size}, "
            f"crc={crc:08x}/{info.CRC:08x}"
        )
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite: {output}")
    temporary.replace(output)
    return {
        "success": True,
        "member": member,
        "output": str(output),
        "size_bytes": size,
        "crc32": f"{crc:08x}",
        "compression_method": info.compress_type,
    }


def main() -> int:
    args = parse_args()
    print(extract_remote_member(args.url, args.member, args.output.resolve()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
