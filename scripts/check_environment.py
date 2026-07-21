#!/usr/bin/env python3
"""Fail-fast environment and SBeA import diagnostics.

The script prints one JSON record per check and exits non-zero if any required
dependency or project probe fails. It never converts an import failure into a
successful environment status.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import platform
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
    "sbea_linux": "sbea_linux",
}


def emit(name: str, ok: bool, **details: object) -> None:
    print(json.dumps({"check": name, "ok": ok, **details}, ensure_ascii=False))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """提供标准CLI帮助；环境诊断本身不允许用参数跳过必检项。"""

    parser = argparse.ArgumentParser(description=__doc__)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    parse_args(argv)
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

    repo = Path(__file__).resolve().parents[1]
    tracker = repo / "SBeA_tracker" / "SBeA-Windows-main"
    vistr_root = tracker / "SocialBehaviorAtlas" / "train_utils" / "vistr"
    try:
        # 发布版__init__依赖未公开GUI/workspace模块；Linux主链使用与训练、评价相同的
        # 命名空间bootstrap，只探测公开核心源码，不能把GUI缺失误报成模型源码缺失。
        from sbea_linux.evaluation.vistr import register_release_namespaces
        from sbea_linux.evaluation.yolact import register_yolact

        register_release_namespaces(tracker, vistr_root)
        register_yolact(repo)
        emit(
            "official_namespace_bootstrap",
            True,
            tracker=str(tracker),
            vistr_root=str(vistr_root),
        )
    except Exception as exc:
        failures.append("official_namespace_bootstrap")
        emit(
            "official_namespace_bootstrap",
            False,
            error=repr(exc),
            traceback=traceback.format_exc(),
        )
    vistr_main_script = vistr_root / "main.py"
    vistr_main_exists = vistr_main_script.is_file() and vistr_main_script.stat().st_size > 0
    emit(
        "vistr_main_script",
        vistr_main_exists,
        file=str(vistr_main_script),
        execution_mode="script_entry_not_package_import",
    )
    if not vistr_main_exists:
        failures.append("vistr_main_script")
    for label, module_name in {
        "project_package": "SocialBehaviorAtlas",
        "vistr_dcn": "_C",
        "vistr_models": "SocialBehaviorAtlas.train_utils.vistr.models",
        "vistr_engine": "SocialBehaviorAtlas.train_utils.vistr.engine",
        "yolact_model": "SocialBehaviorAtlas.train_utils.yolact.yolact",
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
