"""SBeA 的 Linux 原生 Python 复现、训练和批量推理组件。"""

from .dtak import dtak_forward, dtak_similarity, euclidean_frame_distance, gaussian_kernel

__version__ = "0.2.0"

__all__ = [
    "__version__",
    "dtak_forward",
    "dtak_similarity",
    "euclidean_frame_distance",
    "gaussian_kernel",
]
