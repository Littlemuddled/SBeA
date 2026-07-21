#!/usr/bin/env python3
"""严格检查运行环境、GPU、训练依赖和项目关键模块。"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import platform
import subprocess
import sys
import traceback
from pathlib import Path


REQUIRED_IMPORTS = {
    "numpy": "numpy",
    "scipy": "scipy",
    "scipy.io": "scipy.io",
    "h5py": "h5py",
    "opencv": "cv2",
    "torch": "torch",
    "torchvision": "torchvision",
    "tensorflow": "tensorflow",
    "deeplabcut": "deeplabcut",
    "networkx": "networkx",
    "pycocotools": "pycocotools",
    "umap": "umap",
    "sbea": "sbea",
    "training": "training",
    "efficientnet": "efficientnet_pytorch",
}


def emit(name: str, ok: bool, **details: object) -> None:
    print(json.dumps({"check": name, "ok": ok, **details}, ensure_ascii=False))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """解析环境检查和可选 CUDA 扩展构建参数。"""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--build-extensions",
        action="store_true",
        help="检查前重新编译 VisTR 与 YOLACT++ CUDA 扩展",
    )
    parser.add_argument(
        "--build-log-dir",
        type=Path,
        help="保存两个扩展的完整编译日志；省略时直接输出到终端",
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=8,
        help="CUDA 扩展并行编译任务数，默认 8",
    )
    return parser.parse_args(argv)


def _build_extensions(args: argparse.Namespace) -> list[str]:
    """从工程根目录编译两个 CUDA 扩展，并返回失败扩展名称。"""

    if args.jobs < 1:
        raise ValueError("--jobs 必须为正整数")
    project_root = Path(__file__).resolve().parents[2]
    environment = os.environ.copy()
    environment["MAX_JOBS"] = str(args.jobs)
    failures: list[str] = []
    builds = {
        "vistr_dcn_build": project_root / "sbea/models/vistr/models/dcn/setup.py",
        "yolact_dcn_build": project_root / "sbea/models/yolact/dcn/setup.py",
    }
    if args.build_log_dir:
        args.build_log_dir.mkdir(parents=True, exist_ok=True)
    for label, setup_path in builds.items():
        command = [sys.executable, str(setup_path), "build_ext", "--inplace"]
        emit(label, True, state="started", command=command, max_jobs=args.jobs)
        if args.build_log_dir:
            log_path = args.build_log_dir / f"{label}.log"
            with log_path.open("w", encoding="utf-8") as log:
                completed = subprocess.run(
                    command,
                    cwd=project_root,
                    env=environment,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=False,
                )
        else:
            log_path = None
            completed = subprocess.run(
                command,
                cwd=project_root,
                env=environment,
                check=False,
            )
        ok = completed.returncode == 0
        emit(
            label,
            ok,
            state="finished",
            returncode=completed.returncode,
            log=str(log_path) if log_path else None,
        )
        if not ok:
            failures.append(label)
    return failures


def _configure_conda_cuda_toolkit() -> None:
    """优先使用当前 Conda 环境内与 PyTorch 配套的 nvcc 和 CUDA 动态库。"""

    prefix = Path(sys.prefix)
    nvcc = prefix / "bin" / "nvcc"
    if not nvcc.is_file():
        return
    os.environ.setdefault("CUDA_HOME", str(prefix))
    path_parts = os.environ.get("PATH", "").split(os.pathsep)
    if str(prefix / "bin") not in path_parts:
        os.environ["PATH"] = os.pathsep.join([str(prefix / "bin"), *path_parts])


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    _configure_conda_cuda_toolkit()
    tensorflow_library_dirs = [
        Path(sys.prefix) / "lib",
        Path(sys.prefix)
        / "lib"
        / f"python{sys.version_info.major}.{sys.version_info.minor}"
        / "site-packages"
        / "torch"
        / "lib",
    ]
    required_library_dirs = [str(path) for path in tensorflow_library_dirs if path.is_dir()]
    existing_library_path = os.environ.get("LD_LIBRARY_PATH", "")
    existing_parts = existing_library_path.split(os.pathsep) if existing_library_path else []
    if os.environ.get("SBEA_ENV_CHECK_REEXEC") != "1" and any(
        path not in existing_parts for path in required_library_dirs
    ):
        environment = os.environ.copy()
        environment["LD_LIBRARY_PATH"] = os.pathsep.join(
            required_library_dirs + existing_parts
        )
        environment["SBEA_ENV_CHECK_REEXEC"] = "1"
        os.execve(sys.executable, [sys.executable, *sys.argv], environment)

    failures: list[str] = []
    if args.build_extensions:
        failures.extend(_build_extensions(args))
    emit(
        "runtime",
        True,
        python=sys.version,
        executable=sys.executable,
        platform=platform.platform(),
        conda_prefix=os.environ.get("CONDA_PREFIX"),
        cuda_home=os.environ.get("CUDA_HOME"),
    )

    loaded: dict[str, object] = {}
    for label, module_name in REQUIRED_IMPORTS.items():
        try:
            module = importlib.import_module(module_name)
            loaded[label] = module
            emit(label, True, version=getattr(module, "__version__", None))
        except Exception as exc:  # report every dependency independently
            failures.append(label)
            emit(label, False, error=repr(exc), traceback=traceback.format_exc())

    torch = loaded.get("torch")
    if torch is None:
        failures.append("torch_cuda")
        emit("torch_cuda", False, error="torch import failed")
    else:
        try:
            available = bool(torch.cuda.is_available())
            details = {
                "available": available,
                "torch_cuda": torch.version.cuda,
                "device_count": torch.cuda.device_count(),
            }
            if available:
                details["device_0"] = torch.cuda.get_device_name(0)
                probe = torch.ones((256, 256), device="cuda")
                details["probe_sum"] = float(probe.sum().item())
            emit("torch_cuda", available, **details)
            if not available:
                failures.append("torch_cuda")
        except Exception as exc:
            failures.append("torch_cuda")
            emit("torch_cuda", False, error=repr(exc), traceback=traceback.format_exc())

    tensorflow = loaded.get("tensorflow")
    if tensorflow is None:
        failures.append("tensorflow_gpu")
        emit("tensorflow_gpu", False, error="tensorflow import failed")
    else:
        try:
            devices = tensorflow.config.list_physical_devices("GPU")
            available = bool(devices)
            emit(
                "tensorflow_gpu",
                available,
                devices=[device.name for device in devices],
                library_path=os.environ["LD_LIBRARY_PATH"],
            )
            if not available:
                failures.append("tensorflow_gpu")
        except Exception as exc:
            failures.append("tensorflow_gpu")
            emit("tensorflow_gpu", False, error=repr(exc), traceback=traceback.format_exc())

    for label, module_name in {
        "project_package": "sbea",
        "vistr_dcn": "sbea.models.vistr.models.dcn._C",
        "vistr_models": "sbea.models.vistr.models",
        "vistr_engine": "training.segmentation.vistr.engine",
        "yolact_dcn": "sbea.models.yolact.dcn._ext",
        "yolact_model": "sbea.models.yolact.yolact",
        "training_runner": "training.runner",
    }.items():
        try:
            module = importlib.import_module(module_name)
            emit(label, True, file=getattr(module, "__file__", None))
        except Exception as exc:
            failures.append(label)
            emit(label, False, error=repr(exc), traceback=traceback.format_exc())

    emit("summary", not failures, failures=failures)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
