"""SBeA 各阶段的人类可读可视化。

这里与数值算法刻意分包：算法模块负责产生可复验的数据，visualization
模块只读取已经落盘的结果并生成 PNG/MP4。这样调试图不会反向影响模型结果。
"""

from .stage_visualizers import generate_stage_visualizations
from .validation import validate_visual_outputs

__all__ = ["generate_stage_visualizations", "validate_visual_outputs"]
