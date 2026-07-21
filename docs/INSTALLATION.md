# SBeA Linux/Python 安装与命令行使用

本文对应本仓库的 Python 工程版。官方 Windows/MATLAB 目录仍保留作为基线，完整
运行不需要把数据或权重复制进 Git 仓库。

## 1. 路径约定

本次实跑服务器采用：

```text
源码：/home/wk_workspace/code/SBeA
数据根：/mnt/nas/rat_analyze/SBeA
环境：sbea（Python 3.9.15）
GPU：cuda:0
```

公开数据、权重、缓存、日志和输出必须留在数据根目录。`pyproject.toml` 只描述
Python 包；GPU 版 PyTorch、TensorFlow、DeepLabCut 和编译工具链由 Conda 环境文件
统一安装，以免 `pip` 自动换成 CPU 轮子或不兼容的新 CUDA 版本。

## 2. 新服务器完整安装

```bash
export SBEA_CODE_ROOT=/home/wk_workspace/code/SBeA
export SBEA_DATA_ROOT=/mnt/nas/rat_analyze/SBeA
bash "$SBEA_CODE_ROOT/scripts/create_linux_env.sh" \
  2>&1 | tee "$SBEA_DATA_ROOT/logs/create_linux_env.log"
```

脚本执行以下动作：

1. 根据 `SBeA_tracker/SBeA-Windows-main/environment-linux.yml` 创建独立 `sbea`；
2. 把 Conda、pip 和临时缓存放到 NAS；
3. 用 `pip install --no-deps --editable` 注册当前源码；
4. 实测 PyTorch/TensorFlow GPU、OpenCV、DeepLabCut、MAT/HDF5 和关键扩展导入。

脚本发现同名环境时会非零退出，绝不覆盖已有环境。若环境已经存在，只做工程注册：

```bash
/home/miniconda3/bin/conda run -n sbea \
  python -m pip install --no-deps --editable /home/wk_workspace/code/SBeA
```

## 3. 安装后验收

```bash
export SBEA_CODE_ROOT=/home/wk_workspace/code/SBeA
/home/miniconda3/bin/conda run --no-capture-output -n sbea \
  python "$SBEA_CODE_ROOT/scripts/test_cli_packaging.py"

/home/miniconda3/bin/conda run --no-capture-output -n sbea sbea --help
/home/miniconda3/bin/conda run --no-capture-output -n sbea sbea-batch --help
/home/miniconda3/bin/conda run --no-capture-output -n sbea sbea-visualize --help
/home/miniconda3/bin/conda run --no-capture-output -n sbea sbea-validate-visuals --help
/home/miniconda3/bin/conda run --no-capture-output -n sbea sbea-behavior-stability --help
/home/miniconda3/bin/conda run --no-capture-output -n sbea sbea-behavior-consensus --help
```

GPU 与依赖的严格检查：

```bash
/home/miniconda3/bin/conda run --no-capture-output -n sbea \
  python "$SBEA_CODE_ROOT/scripts/check_environment.py" \
  | tee /mnt/nas/rat_analyze/SBeA/logs/check_environment_installed.log
```

检查脚本不会吞掉失败。官方发布包顶层 `__init__.py` 引用的 `create_workspace` 属于未公开
GUI/workspace代码，Linux主链不导入它；检查脚本使用与训练、评价相同的命名空间bootstrap，
逐项要求 VisTR `models`、`engine`、Linux DCN扩展和YOLACT模型可导入，并确认官方
`vistr/main.py` 文件存在。任何核心源码、`.so`、CUDA或TensorFlow GPU缺失都会返回非零。

服务器系统 `nvcc` 为 CUDA 13.0，但 PyTorch 1.13.1 使用 CUDA 11.7。环境文件因此
显式安装 `cuda-nvcc/cuda-cudart-dev 11.7`，并把 `CUDA_HOME` 固定到 Conda 环境；编译
VisTR/YOLACT++ 扩展时必须使用环境内 `nvcc`，不要指向 `/usr/local/cuda-13.0`。

## 4. 四个统一命令

单个 session 完整运行：

```bash
sbea --config configs/custom_dataset.yaml --device cuda:0
```

只校验 YAML、路径、相机数、动物数和关键点定义：

```bash
sbea --config configs/custom_dataset.yaml --validate-only
```

对已有阶段结果补图，不重新跑 GPU 模型：

```bash
sbea-visualize --config configs/custom_dataset.yaml --stages all --force
```

独立解码验收全部 PNG/MP4：

```bash
sbea-validate-visuals \
  --output-dir /mnt/nas/rat_analyze/SBeA/outputs/my_session \
  --output-json /mnt/nas/rat_analyze/SBeA/outputs/my_session/visual_validation.json
```

批量推理：

```bash
sbea-batch \
  --config configs/session_001.yaml \
  --config configs/session_002.yaml \
  --device cuda:0 \
  --output-summary /mnt/nas/rat_analyze/SBeA/outputs/batch_001/summary.json
```

批处理默认遇到第一个失败就停止；只有明确需要收集全部失败时才加
`--continue-on-error`。每个 session 有独立日志和原子更新的 JSON 摘要。

行为图谱跨seed比较与确定性共识也可在安装后直接运行：

```bash
sbea-behavior-stability --help
sbea-behavior-consensus --help
sbea-pairr24m-purity --help
```

它们与`scripts/evaluate_behavior_stability.py`和`scripts/build_behavior_consensus.py`
等价；脚本仅为旧命令兼容层，算法实现位于`sbea_linux/`包内。

PAIR-R24M论文纯度评价示例：

```bash
sbea-pairr24m-purity \
  --data-sample-cell /mnt/nas/rat_analyze/SBeA/data/official_full/extracted/fig4_data/supervised_validation/SBeA_data_sample_cell_20221123.mat \
  --social-labels-dir /mnt/nas/rat_analyze/SBeA/data/official_full/extracted/fig4_data/supervised_validation/social_labels \
  --sub-social-labels-dir /mnt/nas/rat_analyze/SBeA/data/official_full/extracted/fig4_data/supervised_validation/sub_social_labels \
  --source-data-xlsx /mnt/nas/rat_analyze/SBeA/data/paper_source/42256_2023_776_MOESM6_ESM.xlsx \
  --output-dir /mnt/nas/rat_analyze/SBeA/outputs/official_full/pairr24m_purity
```

该命令同时输出CSV、JSON和可直接查看的PNG，并可逐元素核对Nature Fig.4工作簿。

## 5. 可编辑安装与 wheel 的边界

推荐服务器使用可编辑安装：修改 `sbea_linux/` 后立即生效，适合科研复现、断点调试
和逐阶段对比。包本身可以构建 wheel，但官方 YOLACT++、VisTR、DLC 兼容脚本和配置
仍位于完整仓库中；从 wheel 运行时必须提前检出仓库并设置：

```bash
export SBEA_CODE_ROOT=/absolute/path/to/SBeA
```

若源码根缺少 `scripts/` 或 `SBeA_tracker/`，流水线会在启动模型前直接非零退出，不会
生成伪成功状态。数据根、模型和输出继续由 YAML 配置，不写入 wheel。

## 6. 调试建议

- 先用 `--validate-only` 排除配置错误；
- 用 `--stages preflight,sync_check` 验收视频解码、FPS、标定和同步；
- 每次只追加一个阶段，查看 `<output_dir>/stages/<stage>/logs/`；
- 保持 `project.resume: true`，阶段状态和内容指纹允许安全断点续跑；
- 修改输入文件后使用新的 `project.output_dir`，不要覆盖旧实验；
- 自有数据从采集、标注、训练到行为聚类的完整步骤见
  `docs/CUSTOM_DATA_END_TO_END.md`。
