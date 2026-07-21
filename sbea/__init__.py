"""SBeA 多视角三维姿态与社会行为分析工具。"""

from .dtak import dtak_forward, dtak_similarity, euclidean_frame_distance, gaussian_kernel

__version__ = "0.3.0"

__all__ = [
    "__version__",
    "dtak_forward",
    "dtak_similarity",
    "euclidean_frame_distance",
    "gaussian_kernel",
]
