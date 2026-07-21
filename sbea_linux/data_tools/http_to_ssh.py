"""从本机可访问的 HTTP 端点断点续传大文件到远端 NAS。

该工具用于“服务器被下载站拒绝、桌面网络可访问”的场景。数据流不会落到本机磁盘：
HTTP 响应直接写入一个 SSH ``dd`` 进程。远端先保存为 ``.part``，只有大小和 MD5
完全匹配后才原子改名，因而中断任务不会产生一个看似完整的 ZIP。
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import PurePosixPath

import requests


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True)
    parser.add_argument("--ssh-host", required=True, help="例如 root@192.168.0.211")
    parser.add_argument("--remote-part", required=True)
    parser.add_argument("--remote-final", required=True)
    parser.add_argument("--expected-size", type=int, required=True)
    parser.add_argument("--expected-md5", required=True)
    parser.add_argument("--remote-log", required=True)
    parser.add_argument("--remote-pid", required=True)
    parser.add_argument("--remote-status", required=True)
    parser.add_argument("--chunk-mib", type=int, default=8)
    parser.add_argument("--progress-mib", type=int, default=256)
    return parser.parse_args(argv)


def require_remote_absolute(path: str) -> str:
    """限制写入为无父级跳转的远端绝对路径。"""

    parsed = PurePosixPath(path)
    if not parsed.is_absolute() or ".." in parsed.parts:
        raise ValueError(f"Remote path must be absolute without '..': {path}")
    return str(parsed)


def ssh_run(host: str, command: str, *, check: bool = True) -> subprocess.CompletedProcess[str]:
    """运行一个非交互 SSH 命令并保留错误文本。"""

    return subprocess.run(
        ["ssh", "-o", "BatchMode=yes", host, command],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=check,
    )


def remote_size(host: str, path: str) -> int | None:
    command = f"if test -f {shlex.quote(path)}; then stat -c %s {shlex.quote(path)}; fi"
    result = ssh_run(host, command)
    value = result.stdout.strip()
    return int(value) if value else None


def remote_md5(host: str, path: str) -> str:
    result = ssh_run(host, f"md5sum {shlex.quote(path)}")
    fields = result.stdout.split()
    if not fields:
        raise RuntimeError(f"Remote md5sum returned no digest for {path}")
    return fields[0].lower()


def write_remote_text(host: str, path: str, text: str) -> None:
    """通过 dd 写小型状态文件，避免依赖远端 Python。"""

    parent = str(PurePosixPath(path).parent)
    command = (
        f"mkdir -p {shlex.quote(parent)} && "
        f"dd of={shlex.quote(path)} status=none"
    )
    process = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", host, command],
        input=text.encode("utf-8"),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        check=False,
    )
    if process.returncode != 0:
        raise RuntimeError(
            f"Cannot write remote state {path}: "
            f"{process.stderr.decode('utf-8', errors='replace')}"
        )


class TransferLogger:
    """同时写本机 stdout 与远端日志，并立即刷新。"""

    def __init__(self, host: str, remote_log: str) -> None:
        parent = str(PurePosixPath(remote_log).parent)
        command = (
            f"mkdir -p {shlex.quote(parent)} && "
            f"dd of={shlex.quote(remote_log)} status=none"
        )
        self.process = subprocess.Popen(
            ["ssh", "-o", "BatchMode=yes", host, command],
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )

    def emit(self, event: str, **details: object) -> None:
        payload = json.dumps(
            {"time": time.time(), "event": event, **details},
            ensure_ascii=False,
        )
        print(payload, flush=True)
        if self.process.stdin is None:
            raise RuntimeError("Remote log stdin is unavailable")
        self.process.stdin.write((payload + "\n").encode("utf-8"))
        self.process.stdin.flush()

    def close(self) -> None:
        if self.process.stdin is not None:
            self.process.stdin.close()
        return_code = self.process.wait(timeout=30)
        if return_code != 0:
            error = (
                self.process.stderr.read().decode("utf-8", errors="replace")
                if self.process.stderr is not None
                else ""
            )
            print(f"remote logging failed: {error}", file=sys.stderr, flush=True)


def stream_http_to_remote(
    args: argparse.Namespace,
    offset: int,
    logger: TransferLogger,
) -> None:
    """从指定偏移读取 HTTP Range，并顺序追加到远端半文件。"""

    headers = {
        "User-Agent": "Mozilla/5.0",
        "Accept-Encoding": "identity",
        "Range": f"bytes={offset}-{args.expected_size - 1}",
    }
    response = requests.get(args.url, headers=headers, timeout=(30, 300), stream=True)
    response.raise_for_status()
    if response.status_code != 206:
        response.close()
        raise RuntimeError(f"Server ignored resume Range: HTTP {response.status_code}")
    expected_range = f"bytes {offset}-{args.expected_size - 1}/{args.expected_size}"
    if response.headers.get("Content-Range") != expected_range:
        actual = response.headers.get("Content-Range")
        response.close()
        raise RuntimeError(f"Unexpected Content-Range: {actual!r} != {expected_range!r}")

    parent = str(PurePosixPath(args.remote_part).parent)
    append = " oflag=append conv=notrunc" if offset else ""
    command = (
        f"mkdir -p {shlex.quote(parent)} && umask 002 && "
        f"dd of={shlex.quote(args.remote_part)} bs={args.chunk_mib}M"
        f"{append} status=none"
    )
    writer = subprocess.Popen(
        ["ssh", "-o", "BatchMode=yes", args.ssh_host, command],
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    if writer.stdin is None:
        response.close()
        raise RuntimeError("SSH writer stdin is unavailable")

    transferred = offset
    report_bytes = args.progress_mib * 1024 * 1024
    next_report = ((offset // report_bytes) + 1) * report_bytes
    started = time.time()
    try:
        for chunk in response.iter_content(chunk_size=args.chunk_mib * 1024 * 1024):
            if not chunk:
                continue
            writer.stdin.write(chunk)
            transferred += len(chunk)
            if transferred >= next_report:
                elapsed = max(time.time() - started, 1e-9)
                logger.emit(
                    "progress",
                    bytes=transferred,
                    total=args.expected_size,
                    percent=100.0 * transferred / args.expected_size,
                    mebibytes_per_second=(transferred - offset) / elapsed / 1024**2,
                )
                next_report += report_bytes
    finally:
        response.close()
        writer.stdin.close()
    return_code = writer.wait()
    if return_code != 0:
        error = (
            writer.stderr.read().decode("utf-8", errors="replace")
            if writer.stderr is not None
            else ""
        )
        raise RuntimeError(f"SSH writer failed with {return_code}: {error}")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    for name in ("remote_part", "remote_final", "remote_log", "remote_pid", "remote_status"):
        setattr(args, name, require_remote_absolute(getattr(args, name)))
    if args.expected_size <= 0 or args.chunk_mib <= 0 or args.progress_mib <= 0:
        raise ValueError("Sizes and chunk settings must be positive")
    expected_md5 = args.expected_md5.lower()
    if len(expected_md5) != 32 or any(value not in "0123456789abcdef" for value in expected_md5):
        raise ValueError("expected-md5 must contain 32 hexadecimal characters")
    if args.remote_part == args.remote_final:
        raise ValueError("remote-part and remote-final must differ")

    # PID 是本机传输控制进程ID，日志中明确记录主机名，便于后续定位和断点续传。
    write_remote_text(args.ssh_host, args.remote_pid, f"{os.getpid()}\n")
    logger = TransferLogger(args.ssh_host, args.remote_log)
    status = 1
    try:
        logger.emit(
            "start",
            controller_pid=os.getpid(),
            controller_platform=sys.platform,
            url=args.url,
            remote_part=args.remote_part,
            remote_final=args.remote_final,
            expected_size=args.expected_size,
            expected_md5=expected_md5,
        )

        final_size = remote_size(args.ssh_host, args.remote_final)
        if final_size is not None:
            if final_size != args.expected_size:
                raise RuntimeError(
                    f"Existing final file has wrong size {final_size}; refusing to overwrite"
                )
            digest = remote_md5(args.ssh_host, args.remote_final)
            if digest != expected_md5:
                raise RuntimeError(
                    f"Existing final file MD5 {digest} differs; refusing to overwrite"
                )
            logger.emit("already_verified", bytes=final_size, md5=digest)
            status = 0
            return 0

        offset = remote_size(args.ssh_host, args.remote_part) or 0
        if offset > args.expected_size:
            raise RuntimeError(
                f"Remote part is larger than expected: {offset} > {args.expected_size}"
            )
        logger.emit("resume", offset=offset, remaining=args.expected_size - offset)
        if offset < args.expected_size:
            stream_http_to_remote(args, offset, logger)

        size = remote_size(args.ssh_host, args.remote_part)
        if size != args.expected_size:
            raise RuntimeError(f"Transferred size mismatch: {size} != {args.expected_size}")
        logger.emit("size_verified", bytes=size)
        digest = remote_md5(args.ssh_host, args.remote_part)
        if digest != expected_md5:
            raise RuntimeError(f"MD5 mismatch: {digest} != {expected_md5}")
        logger.emit("md5_verified", md5=digest)

        # part 与 final 位于同一 NAS 目录，rename 是原子的；final 已存在时 mv -n 不覆盖。
        command = (
            f"if test -e {shlex.quote(args.remote_final)}; then exit 3; fi; "
            f"mv {shlex.quote(args.remote_part)} {shlex.quote(args.remote_final)}"
        )
        ssh_run(args.ssh_host, command)
        logger.emit("complete", remote_final=args.remote_final, bytes=size, md5=digest)
        status = 0
        return 0
    except Exception as error:
        logger.emit("failed", error=repr(error))
        raise
    finally:
        try:
            write_remote_text(args.ssh_host, args.remote_status, f"{status}\n")
        finally:
            logger.close()


if __name__ == "__main__":
    raise SystemExit(main())
