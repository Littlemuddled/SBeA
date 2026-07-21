#!/usr/bin/env python3
"""读取服务器端 CUDA、TensorFlow 和 PyTorch 动态库环境。

所有探测逻辑在服务器 Python 中执行，避免本机 shell 对路径和引号的改写。
探测只读，不安装包、不修改环境。
"""

from __future__ import annotations

import argparse
import subprocess
import sys


REMOTE_PROGRAM = r'''
import glob
import json
import os
import subprocess
import sys
import ctypes

result = {
    "python": sys.executable,
    "version": sys.version,
    "prefix": sys.prefix,
    "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    "ld_library_path": os.environ.get("LD_LIBRARY_PATH", ""),
    "cuda_paths": sorted(glob.glob("/usr/local/cuda*/lib64")),
    "conda_cuda_libs": sorted(glob.glob(os.path.join(sys.prefix, "lib", "libcu*.so*"))),
    "conda_cudnn_libs": sorted(glob.glob(os.path.join(sys.prefix, "lib", "libcudnn*.so*"))),
    "torch_libs": sorted(glob.glob(os.path.join(sys.prefix, "lib", "python*", "site-packages", "torch", "lib", "libcu*.so*"))),
    "tensorflow_libs": sorted(glob.glob(os.path.join(sys.prefix, "lib", "python*", "site-packages", "tensorflow", "python", "_pywrap_tensorflow_internal.so"))),
}
library_dirs = [
    os.path.join(sys.prefix, "lib"),
    os.path.join(sys.prefix, "lib", f"python{sys.version_info.major}.{sys.version_info.minor}", "site-packages", "torch", "lib"),
]
result["recommended_ld_library_path"] = ":".join(path for path in library_dirs if os.path.isdir(path))
os.environ["LD_LIBRARY_PATH"] = result["recommended_ld_library_path"]
for library in ("libcudart.so.11.0", "libcublas.so.11", "libcublasLt.so.11", "libcusolver.so.11", "libcusparse.so.11", "libcudnn.so.8"):
    try:
        ctypes.CDLL(library, mode=ctypes.RTLD_GLOBAL)
        result.setdefault("ctypes_libraries", {})[library] = "ok"
    except OSError as exc:
        result.setdefault("ctypes_libraries", {})[library] = str(exc)
ldconfig = subprocess.run(["ldconfig", "-p"], text=True, capture_output=True, check=False)
result["ldconfig_cuda_lines"] = [line for line in ldconfig.stdout.splitlines() if any(token in line for token in ("libcudart", "libcublas", "libcudnn", "libcusolver"))]
try:
    import torch
    result["torch"] = {"version": torch.__version__, "cuda_version": torch.version.cuda, "is_available": torch.cuda.is_available(), "device_count": torch.cuda.device_count()}
except Exception as exc:
    result["torch_error"] = f"{type(exc).__name__}: {exc}"
try:
    import tensorflow as tf
    result["tensorflow"] = {"version": tf.__version__, "built_with_cuda": bool(tf.test.is_built_with_cuda()), "physical_gpus": [device.name for device in tf.config.list_physical_devices("GPU")], "build_info": getattr(tf.sysconfig, "get_build_info", lambda: {})()}
except Exception as exc:
    result["tensorflow_error"] = f"{type(exc).__name__}: {exc}"
print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
'''


def main() -> int:
    parser = argparse.ArgumentParser(description="探测服务器 Python/CUDA 动态库")
    parser.add_argument("--host", default="root@192.168.0.211")
    parser.add_argument("--python", default="/home/miniconda3/envs/sbea/bin/python")
    args = parser.parse_args()
    completed = subprocess.run(
        ["ssh", args.host, args.python, "-"],
        input=REMOTE_PROGRAM,
        text=True,
        encoding="utf-8",
        capture_output=True,
        check=False,
    )
    sys.stdout.write(completed.stdout)
    sys.stderr.write(completed.stderr)
    return completed.returncode


if __name__ == "__main__":
    raise SystemExit(main())
