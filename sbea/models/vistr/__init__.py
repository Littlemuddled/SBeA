"""VisTR 实例分割模型。"""

from .models import build_model


def install_batched_vistr_forward(*args, **kwargs):
    """按需安装批量前向兼容逻辑，避免导入包时初始化 CUDA。"""

    from .batching import install_batched_vistr_forward as implementation

    return implementation(*args, **kwargs)


__all__ = ["build_model", "install_batched_vistr_forward"]
