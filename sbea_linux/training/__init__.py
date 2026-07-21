"""Linux 训练兼容层。

这里集中放置对发布版训练代码的最小兼容实现。官方目录保持原样，便于后续逐项
核对迁移结果和追溯论文实现。
"""

def install_batched_vistr_forward(*args, **kwargs):
    """惰性加载PyTorch兼容层，避免纯配置工具被GPU框架连带依赖。"""

    from .vistr_batch import install_batched_vistr_forward as implementation

    return implementation(*args, **kwargs)

__all__ = ["install_batched_vistr_forward"]
