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
│   ├── cli/                    # 可视化、验收和批处理命令行适配
│   ├── behavior/               # 社会特征、L1/L2、ACA和行为图谱命令
│   ├── config_tools/           # 配置物化、模型来源哈希和消融输入契约
│   ├── data_tools/             # 公开/自定义数据集、标注和manifest构建
│   │   ├── reid_custom.py      # 完整会话裁剪、指纹、防泄漏和数据集库存
│   ├── evaluation/             # 各模型选模、门禁、3D与行为精度评价
│   ├── inference/              # Linux分割、DLC、ReID和多视角重建后端
│   ├── monitoring/             # GPU/CPU/内存/耗时资源采样与汇总
│   ├── pipeline/               # 阶段编排、状态、日志、断点续跑
│   │   ├── runner.py
│   │   ├── runtime.py
│   │   └── stages/
│   │       ├── inference.py    # 预检、视觉推理、3D、身份、质量
│   │       ├── training.py     # 视觉训练数据、四类模型训练编排
│   │       └── behavior.py     # 社会特征、DTAK/ACA、聚类和图谱
│   ├── visualization/          # 与算法解耦的 PNG/MP4 渲染和硬校验
│   │   ├── common.py
│   │   └── stage_visualizers.py
│   ├── training/               # 模型初始化、checkpoint和训练契约工具
│   ├── calibration.py          # MATLAB/OpenCV 标定读取和投影
│   ├── reid.py                 # 身份分配与时序连续性修正
│   ├── social_features.py      # 多动物社会特征
│   ├── dtak.py                 # 官方 DTAK 定义
│   ├── dtak_numba.py           # CPU JIT 加速
│   └── aca.py                  # 官方 ACA/HACA 递推及 CUDA segment-DTAK
├── SBeA_tracker/               # 官方发布代码，只读基线
└── SBeA_mapper/                # 官方 MATLAB Mapper，只读基线
```

`scripts/*.py` 只保留兼容壳；标准安装入口由 `pyproject.toml` 注册为 `sbea`、
`sbea-batch`、`sbea-visualize`、`sbea-validate-visuals`、
`sbea-behavior-stability`、`sbea-behavior-consensus`和
`sbea-pairr24m-purity`、`sbea-reid-select`。新增业务逻辑不得再直接塞进
入口脚本；可复用算法放 `sbea_linux`，阶段编排放 `pipeline`，渲染放
`visualization`，参数适配放 `sbea_linux/cli`。

正式模型选择也按职责拆分：训练入口只写checkpoint和完整超参数；`evaluation`只读取
固定valid/holdout协议并生成JSON、CSV、图片或视频；`config_tools`在最终推理前复核报告、
checkpoint路径和SHA-256。跨会话或外部相机数据是否参与选模必须作为布尔字段写入报告，
不能仅靠文档约定。

自定义ReID选模实现位于 `sbea_linux.evaluation.reid_custom_selection`，CLI实现位于
`reid_custom_selection_cli`；`scripts/select_reid_checkpoint.py`只负责兼容旧的
`python scripts/...`调用。选择器只接受`split=val`摘要，要求候选共享manifest和类别
顺序，并验证训练超参数、checkpoint及评价图片；独立test摘要在接口层直接拒绝。

自定义ReID数据构建逻辑位于 `sbea_linux.data_tools.reid_custom`，
`scripts/create_reid_crops.py`和`scripts/build_custom_reid_dataset.py`只是兼容入口。统一
`reid_dataset`阶段从YAML读取按相机名映射的完整会话，按`dataset.cameras`顺序生成多视角
拼图；视频和mask都进入SHA-256契约，视频内容重复会在写裁剪前失败。配置层要求每个身份有
独立train/val，数据层再检查单鼠mask、精确裁剪库存、逐图解码和每会话样本拼图。
`reid_manifest`会自动合并该阶段输出与可选的预裁剪`source_roots`。

教程命令的持续回归位于 `sbea_linux.evaluation.documentation_commands`，兼容入口为
`scripts/audit_documented_commands.py`。它不运行模型，但会真实导入教程引用的Python
入口、检查Shell语法、仓库配置和当前环境控制台命令，并把每项输出写入可审计JSON/日志。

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

身份阶段同时写最终标准名 `<stem>-id3d.mat` 和兼容名
`<stem>-model-id3d.mat`。标准名由兼容产物原子复制并逐字节核对，最终审计再分别与
`identity_predictions.npz`逐元素比较；重建阶段同名MAT只是身份分类前的临时轨迹，位于
不同stage目录，不能混作最终带身份结果。

## 数据与代码隔离

- Git 仓库只保存代码、YAML 和小型文档。
- 视频、权重、缓存、训练集和输出统一放 `/mnt/nas/rat_analyze/SBeA`。
- 配置中使用绝对路径，禁止依赖当前工作目录猜数据位置。
- 一个参数实验使用一个新的 `project.output_dir`，不覆盖已有结果。
- `manifest.json` 保存配置指纹；外部分割、姿态、3D 输入使用内容 SHA-256。
- ReID原始会话按内容指纹进入顶层manifest和数据集摘要；同路径内容变化拒绝续跑。
- 断点续跑会重新检查结果，不把一个 `status.json` 当作充分证据。
- 相机数、动物数、关键点数、FPS和帧数从配置或输入数组推导；VisTR query和matcher数量
  由`dataset.animal_count`统一设置，禁止在推理入口保留二鼠特例。

命令行 `--stages` 是同一配置上的执行子集，不进入数值结果配置指纹，因此可以按教程逐段
运行；但它会作为 `requested_stages` 写入本次manifest，并在配置加载时启用对应训练初始化、
行为顺序和未来模型检查。空、重复或未知阶段在创建/改写输出目录前直接拒绝。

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
| behavior_consensus | 多seed时间线、共指派热图和共识转换图 |
| reid_dataset | 每会话裁剪拼图、数据集摘要和跨split样本库存 |
| PAIR-R24M purity evaluation | 上层14类误差棒、下层405类直方图、Source Data对照 |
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
