#!/usr/bin/env python3
"""Range-download selected members from Figshare's Deflate64 ZIP archive.

Dependencies (kept outside the SBeA runtime environment if preferred):
    pip install remotezip requests inflate64 zstandard
"""

from __future__ import annotations

import argparse
import binascii
import re
import struct
import zlib
from pathlib import Path, PurePosixPath
from typing import BinaryIO, Iterable

import inflate64
import requests
import zstandard
from remotezip import RemoteZip


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--member", action="append", default=[])
    parser.add_argument("--match-regex", help="Full member-name regular expression")
    parser.add_argument("--flatten", action="store_true")
    parser.add_argument("--list-only", action="store_true")
    return parser.parse_args()


class RangeClient:
    def __init__(self, url: str) -> None:
        self.url = url
        self.headers = {"User-Agent": "Mozilla/5.0"}

    def get(self, start: int, end: int, *, stream: bool = False) -> requests.Response:
        response = requests.get(
            self.url,
            headers={**self.headers, "Range": f"bytes={start}-{end}"},
            timeout=180,
            stream=stream,
        )
        response.raise_for_status()
        if response.status_code != 206:
            response.close()
            raise RuntimeError(f"Server ignored byte range {start}-{end}: HTTP {response.status_code}")
        expected = end - start + 1
        content_length = int(response.headers.get("Content-Length", -1))
        if content_length != expected:
            response.close()
            raise RuntimeError(f"Range length mismatch: {content_length} != {expected}")
        return response


def data_offset(client: RangeClient, header_offset: int) -> int:
    with client.get(header_offset, header_offset + 29) as response:
        local = response.content
    fields = struct.unpack("<4s5H3L2H", local)
    signature, name_length, extra_length = fields[0], fields[-2], fields[-1]
    if signature != b"PK\x03\x04":
        raise RuntimeError(f"Invalid local ZIP header at {header_offset}: {signature!r}")
    return header_offset + 30 + name_length + extra_length


def decode_chunks(method: int, chunks: Iterable[bytes]) -> Iterable[bytes]:
    if method == 0:
        yield from chunks
        return
    if method == 8:
        decoder = zlib.decompressobj(-15)
        for chunk in chunks:
            if output := decoder.decompress(chunk):
                yield output
        if output := decoder.flush():
            yield output
        if not decoder.eof:
            raise RuntimeError("Truncated Deflate stream")
        return
    if method == 9:
        decoder = inflate64.Inflater()
        for chunk in chunks:
            if output := decoder.inflate(chunk):
                yield output
        if not decoder.eof:
            raise RuntimeError("Truncated Deflate64 stream")
        return
    if method == 93:
        decoder = zstandard.ZstdDecompressor().decompressobj()
        for chunk in chunks:
            if output := decoder.decompress(chunk):
                yield output
        if output := decoder.flush():
            yield output
        if not decoder.eof:
            raise RuntimeError("Truncated Zstandard stream")
        return
    raise RuntimeError(f"Unsupported ZIP compression method: {method}")


def extract_member(client: RangeClient, info: object, target: Path) -> None:
    start = data_offset(client, info.header_offset)
    end = start + info.compress_size - 1
    target.parent.mkdir(parents=True, exist_ok=True)
    crc = 0
    size = 0
    with client.get(start, end, stream=True) as response, target.open("wb") as output:
        compressed_chunks = response.iter_content(chunk_size=8 * 1024 * 1024)
        for chunk in decode_chunks(info.compress_type, compressed_chunks):
            write_chunk(output, chunk)
            crc = binascii.crc32(chunk, crc)
            size += len(chunk)
    crc &= 0xFFFFFFFF
    if size != info.file_size:
        raise RuntimeError(f"Size mismatch for {info.filename}: {size} != {info.file_size}")
    if crc != info.CRC:
        raise RuntimeError(f"CRC mismatch for {info.filename}: {crc:08x} != {info.CRC:08x}")
    print(f"verified\t{size}\tcrc={crc:08x}\t{target}", flush=True)


def write_chunk(output: BinaryIO, chunk: bytes) -> None:
    written = output.write(chunk)
    if written != len(chunk):
        raise OSError(f"Short write: {written} != {len(chunk)}")


def main() -> int:
    args = parse_args()
    if not args.member and not args.match_regex:
        raise SystemExit("Specify at least one --member or --match-regex; full-archive extraction is disabled")
    pattern = re.compile(args.match_regex) if args.match_regex else None
    client = RangeClient(args.url)
    with RemoteZip(args.url, headers=client.headers) as archive:
        infos = archive.infolist()
    requested = set(args.member)
    selected = [
        info
        for info in infos
        if not info.is_dir()
        and (info.filename in requested or (pattern is not None and pattern.fullmatch(info.filename)))
    ]
    found = {info.filename for info in selected}
    missing = requested - found
    if missing:
        raise KeyError(f"Members not found: {sorted(missing)}")
    if not selected:
        raise RuntimeError("Selection matched no archive members")
    for info in selected:
        print(
            f"selected\t{info.file_size}\tcompressed={info.compress_size}\t"
            f"method={info.compress_type}\t{info.filename}"
        )
    if args.list_only:
        return 0
    for info in selected:
        relative = Path(PurePosixPath(info.filename).name) if args.flatten else Path(*PurePosixPath(info.filename).parts)
        extract_member(client, info, args.output_dir / relative)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
