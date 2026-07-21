#!/usr/bin/env python3
"""检查官方 Windows ``train_id.pyd`` 暴露的训练接口和运行时常量。

该脚本只用于复现取证，不执行训练、不修改数据。官方没有发布 ReID 训练源码，
但 Cython 扩展仍会暴露函数签名、文档字符串和部分模块级对象；把这些信息固定
输出后，可以避免 Linux 迁移时凭经验猜测训练参数。
"""

from __future__ import annotations

import argparse
import importlib.util
import inspect
import sys
import tempfile
import traceback
import types
from pathlib import Path


class _Dummy:
    """仅供扩展导入阶段解析可选依赖名称，任何实际调用都会明确失败。"""

    def __init__(self, *args, **kwargs) -> None:
        del args, kwargs

    def __call__(self, *args, **kwargs):
        del args, kwargs
        raise RuntimeError("取证脚本的可选依赖占位对象不能用于执行训练")


class _LazyStub(types.ModuleType):
    """为未安装的绘图/度量依赖提供惰性属性，避免仅导入时失败。"""

    def __getattr__(self, name: str):
        del name
        return _Dummy


class _ProbeValue:
    """记录配置键读取并提供保守标量转换，让取证尽量推进到数据阶段。"""

    def __init__(self, path: str) -> None:
        self.path = path

    def __getitem__(self, key: object):
        child = f"{self.path}.{key}"
        print(f"config_access={child}")
        known = {
            "config.seed": 1234,
            "config.pretrained_size": 224,
            "config.pretrained_means": [0.485, 0.456, 0.406],
            "config.pretrained_stds": [0.229, 0.224, 0.225],
            "config.RandomRotation": 10,
        }
        if child in known:
            return known[child]
        return _ProbeValue(child)

    def __int__(self) -> int:
        return 1

    def __index__(self) -> int:
        return 1

    def __float__(self) -> float:
        return 0.001

    def __bool__(self) -> bool:
        return False

    def __str__(self) -> str:
        return "probe"

    def __fspath__(self) -> str:
        return "probe"

    def __iter__(self):
        return iter(())

    def __add__(self, other: object):
        del other
        return self

    __radd__ = __add__

    def __mul__(self, other: object):
        del other
        return self

    __rmul__ = __mul__

    def __truediv__(self, other: object):
        del other
        return self

    def __rtruediv__(self, other: object):
        del other
        return self


class _ProbeYAML:
    """替代YAML解析器，只记录官方代码实际访问的键。"""

    def __init__(self, *args, **kwargs) -> None:
        del args, kwargs

    def load(self, stream: object) -> _ProbeValue:
        del stream
        return _ProbeValue("config")


class _ProbeStop(RuntimeError):
    """表示取证已到达预定边界，不是官方代码失败。"""


class _ProbeImageFolder:
    """记录官方为 train/valid 构造的 torchvision transform。"""

    def __init__(self, root: str, transform: object = None, **kwargs) -> None:
        print(f"imagefolder root={root} transform={transform!r} kwargs={kwargs!r}")
        self.root = root
        self.transform = transform
        self.classes = [f"A{index}" for index in range(1, 11)]
        self.class_to_idx = {name: index for index, name in enumerate(self.classes)}

    def __len__(self) -> int:
        return 10


def _probe_dataloader(*args, **kwargs):
    """打印 DataLoader 契约后停止，避免真正创建模型或运行训练。"""

    dataset = args[0] if args else kwargs.get("dataset")
    print(
        "dataloader "
        f"dataset={type(dataset).__name__} args={args[1:]!r} kwargs={kwargs!r}"
    )
    raise _ProbeStop("DataLoader contract captured")


def _install_optional_import_stubs() -> None:
    """补齐取证环境没有的 sklearn 和 metric-learning 命名空间。

    官方扩展在模块初始化时导入这些包，但本脚本不调用相应训练/评价函数，
    因此占位对象不会改变取证结果，也不会掩盖实际训练错误。
    """

    names = (
        "sklearn",
        "sklearn.metrics",
        "pytorch_metric_learning",
        "pytorch_metric_learning.distances",
        "pytorch_metric_learning.losses",
        "pytorch_metric_learning.miners",
        "pytorch_metric_learning.reducers",
        "pytorch_metric_learning.utils",
        "pytorch_metric_learning.utils.accuracy_calculator",
        "torchcam",
        "torchcam.methods",
    )
    for name in names:
        if name not in sys.modules:
            module = _LazyStub(name)
            module.__path__ = []
            sys.modules[name] = module


def _namespace(name: str, path: Path) -> None:
    """注册轻量命名空间包，使扩展可以按官方包名解析相对导入。"""

    module = types.ModuleType(name)
    module.__path__ = [str(path)]
    sys.modules[name] = module


def load_extension(repo: Path):
    """按 CPython 扩展要求的完整模块名加载 ``train_id.pyd``。"""

    root = repo / "SBeA_tracker" / "SBeA-Windows-main" / "SocialBehaviorAtlas"
    train_utils = root / "train_utils"
    _install_optional_import_stubs()
    _namespace("SocialBehaviorAtlas", root)
    _namespace("SocialBehaviorAtlas.train_utils", train_utils)
    _namespace(
        "SocialBehaviorAtlas.train_utils.reid_models",
        train_utils / "reid_models",
    )
    name = "SocialBehaviorAtlas.train_utils.train_id"
    path = train_utils / "train_id.pyd"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"无法创建扩展加载器: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _safe_repr(value: object) -> str:
    """只输出短小、确定性的常量，跳过模型和模块等大型对象。"""

    if isinstance(value, (str, int, float, bool, type(None))):
        return repr(value)
    if isinstance(value, (tuple, list)) and len(value) <= 20:
        if all(isinstance(item, (str, int, float, bool, type(None))) for item in value):
            return repr(value)
    return f"<{type(value).__module__}.{type(value).__name__}>"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument(
        "--probe-train-id",
        action="store_true",
        help="在临时空目录调用train_id一次，只记录第一个输入契约错误",
    )
    args = parser.parse_args()
    module = load_extension(args.repo.resolve())

    print(f"module={module.__name__}")
    for name in sorted(module.__dict__):
        if name.startswith("__"):
            continue
        value = module.__dict__[name]
        if inspect.isroutine(value):
            try:
                signature = inspect.signature(value)
            except (TypeError, ValueError):
                signature = "<unknown>"
            print(f"function {name}{signature} doc={value.__doc__!r}")
        elif name.isupper() or isinstance(value, (str, int, float, bool, tuple, list)):
            print(f"constant {name}={_safe_repr(value)}")
    if args.probe_train_id:
        with tempfile.TemporaryDirectory(prefix="sbea-reid-pyd-") as temporary:
            config = Path(temporary) / "models" / "configs" / "config_reid.yaml"
            config.parent.mkdir(parents=True)
            config.write_text("# forensic placeholder\n", encoding="utf-8")
            module.YAML = _ProbeYAML
            if hasattr(module, "datasets"):
                module.datasets.ImageFolder = _ProbeImageFolder
            module.DataLoader = _probe_dataloader
            if hasattr(module, "data"):
                module.data.DataLoader = _probe_dataloader
            try:
                module.train_id(temporary, "forensic_dataset")
            except _ProbeStop as error:
                print(f"train_id_probe_complete={error}")
            except Exception as error:  # 官方扩展异常类型本身也是取证结果。
                print(f"train_id_probe={type(error).__name__}: {error}")
                traceback.print_exc(limit=5)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
