# SBeA Linux/Python 工程结构

## 设计边界

最终运行链路只依赖 Python，不调用 MATLAB，也不加载 Windows `.pyd/.dll`。官方
Windows/MATLAB 文件保留在原目录，仅用于复现依据、接口比对和结果契约，不覆盖、
不删除。

工程按职责分层：

```text
SBeA/
├── configs/                    # 只保存可版本管理的 YAML 参数
├── docs/                       # 复现记录、接入教程、工程说明
├── scripts/                    # 薄命令行入口和官方兼容入口
├── sbea_linux/                 # Linux/Python 可导入包
│   ├── pipeline/               # 阶段编排、状态、日志、断点续跑
│   │   ├── runner.py
│   │   ├── runtime.py
│   │   └── stages/
│   │       ├── inference.py    # 预检、视觉推理、3D、身份、质量
│   │       ├── training.py     # 四类模型训练编排
│   │       └── behavior.py     # 社会特征、DTAK/ACA、聚类和图谱
│   ├── visualization/          # 与算法解耦的 PNG/MP4 渲染和硬校验
│   │   ├── common.py
│   │   └── stage_visualizers.py
│   ├── calibration.py          # MATLAB/OpenCV 标定读取和投影
│   ├── reid.py                 # 身份分配与时序连续性修正
│   ├── social_features.py      # 多动物社会特征
│   ├── dtak.py                 # 官方 DTAK 定义
│   ├── dtak_numba.py           # CPU JIT 加速
│   └── aca.py                  # 官方 ACA/HACA 递推及 CUDA segment-DTAK
├── SBeA_tracker/               # 官方发布代码，只读基线
└── SBeA_mapper/                # 官方 MATLAB Mapper，只读基线
```

`scripts/run_pipeline.py` 只负责导入 `sbea_linux.pipeline.main`。新增业务逻辑不得再
直接塞进入口脚本；可复用算法放 `sbea_linux`，阶段编排放 `pipeline`，渲染放
`visualization`，命令行参数适配才放 `scripts`。

## 阶段目录契约

每个推理阶段使用固定目录：

```text
<output_dir>/
├── manifest.json
└── stages/<stage>/
    ├── status.json
    ├── logs/
    ├── 数值结果（JSON/CSV/NPZ/MAT）
    └── visualizations/
        ├── stage_summary.png
        ├── 阶段专用 PNG/MP4
        └── visualization_manifest.json
```

训练阶段对应 `<output_dir>/training/<stage>/`。阶段只有同时满足以下条件才算工程
完成：

1. 子命令返回 0；
2. 摘要声明的数值文件真实存在且非空；
3. 数组维度、帧数、动物数、关键点数符合配置；
4. `visualization.required: true` 时至少存在一个非空 PNG/MP4；
5. `visualization_manifest.json` 能逐项找到这些可视化文件。

## 数据与代码隔离

- Git 仓库只保存代码、YAML 和小型文档。
- 视频、权重、缓存、训练集和输出统一放 `/mnt/nas/rat_analyze/SBeA`。
- 配置中使用绝对路径，禁止依赖当前工作目录猜数据位置。
- 一个参数实验使用一个新的 `project.output_dir`，不覆盖已有结果。
- `manifest.json` 保存配置指纹；外部分割、姿态、3D 输入使用内容 SHA-256。
- 断点续跑会重新检查结果，不把一个 `status.json` 当作充分证据。

## 可视化与算法解耦

可视化只读取已经写入的结果，不参与模型输入、不修改数值数组。这样修改颜色、
采样帧数或视频 FPS 不会改变分割、姿态、3D、身份和行为结果。

默认输出包括：

| 阶段 | 人类可读输出 |
|---|---|
| preflight | 多相机首帧拼图 |
| sync_check | 运动信号和时延相关曲线 |
| segmentation | 每相机实例 mask 叠加视频 |
| pose2d | 每相机关键点/骨架叠加视频 |
| reconstruction | 3D 俯视骨架视频、轨迹图 |
| identity | 带身份 3D 视频、身份时间轴 |
| quality_report | 重投影、轨迹、骨架和最差帧总览 |
| social_features | 速度、距离、社会姿态特征图 |
| behavior_l1 | 三模态 UMAP 和逐帧标签 |
| behavior_l2_init | 传播相似度和初始化聚类 |
| behavior_l2_aca | ACA 目标曲线和最终切分 |
| behavior_map | 行为图谱和转换图总览 |
| training stages | 样本拼图、阶段摘要、已有训练曲线/视频 |

已有数值结果可以单独补图，不重跑 GPU 模型：

```bash
python scripts/visualize_pipeline.py \
  --config configs/custom_dataset.yaml \
  --stages all
```

需要覆盖旧预览时显式加 `--force`。不加时会校验 manifest 后快速跳过。

独立媒体验收使用 `scripts/validate_visual_outputs.py`；它会实际解码图片，以及视频的
首、中、末帧，并拒绝空白常量图、过小文件和越出 stage 目录的 manifest 路径。

## 调试顺序

出现问题时从最靠前的失败阶段处理，不跨阶段猜测：

1. 查看 `<stage>/logs/*.log` 中第一处异常；
2. 查看阶段 summary 和 `status.json`；
3. 打开 `visualizations/stage_summary.png`；
4. 打开专用叠加视频/诊断图定位帧号；
5. 用 `--stages <单阶段>` 最小复现；
6. 修复后使用新的输出目录，或在确认输入和配置未变时断点续跑。

不要捕获异常后写空数组、全零 mask 或伪造 status。任何维度或可视化不满足契约
都应返回非零。
