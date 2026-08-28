# SBeA

SBeA 是一个面向多视角多鼠视频的 Linux Python 工程，覆盖模型训练、实例分割、
二维姿态、身份识别、跨视角匹配、三维重建、身份连续性修正、行为切分、DTAK、
UMAP 聚类和行为图谱。

## 工程边界

- `sbea/`：可安装的推理与行为分析包。
- `training/`：独立训练工程，不进入 wheel。
- `scripts/`：用户命令行入口，不放业务实现。
- `tests/`：单元、集成和端到端测试。
- `configs/`：公开数据示例和自定义数据模板。
- `local/`：本机工具、私有配置和临时文件，Git 完全忽略。
- 数据、模型、缓存和输出统一放在 `/mnt/nas/rat_analyze/SBeA/SBeA`；输入数据和模型在
  `data/public_data`，运行产物在 `outputs`。

## 已验证链路

```text
多视角视频（原生模式使用 VisTR；当前 rec11 回放使用已验收的 SAM3 mask）
  -> 实例分割与时序跟踪
  -> DeepLabCut 二维关键点
  -> EfficientNet 身份识别
  -> 跨视角匹配与稳健三角化
  -> 带身份三维轨迹
  -> 社会特征与行为切分
  -> DTAK、UMAP、聚类与行为图谱
```

公开数据验收使用 4 个视角、每路 30 秒、900 帧、2 只鼠和 16 个关键点，已生成
真实的 `raw3d.npz`、`rot3d.npz`、`id3d.npz`、81 个行为模块、3 个粗粒度行为簇
以及分割、姿态和行为阶段的图片和视频。行为共识平均成员 ARI 为 `0.490265`，未通过 `0.5`
稳定性门禁；详细结果见
[PUBLIC_DATA_VALIDATION.md](docs/PUBLIC_DATA_VALIDATION.md)。

## 快速开始

```bash
conda activate sbea
python scripts/check_environment.py
python scripts/run_pipeline.py \
  --config configs/public_rec11_replay_npz.yaml \
  --device cuda:0
```

训练、推理和评估相互独立：

```bash
python scripts/train.py \
  --config configs/custom_dataset.yaml \
  --stages yolact_dataset,yolact_train \
  --device cuda:0

python scripts/evaluate.py reid \
  --checkpoint /mnt/nas/rat_analyze/SBeA/SBeA/data/public_data/models/my_project/reid.pt \
  --manifest /mnt/nas/rat_analyze/SBeA/SBeA/data/public_data/my_project/reid/manifest.csv \
  --output-root /mnt/nas/rat_analyze/SBeA/SBeA/outputs/my_project/evaluation/reid \
  --device cuda:0

python scripts/run_pipeline.py \
  --config configs/custom_dataset.yaml \
  --device cuda:0
```

每个成功阶段都必须产生数值文件以及可直接查看的图片或视频。任何空结果、维度
错误、非有限值、模型加载不完整或质量门禁失败都会返回非零状态。

## 文档

- [安装与环境](docs/INSTALLATION.md)
- [工程架构](docs/ARCHITECTURE.md)
- [自定义数据完整教程](docs/CUSTOM_DATA_GUIDE.md)
- [公开数据验收结果](docs/PUBLIC_DATA_VALIDATION.md)

## 许可证

项目主体按 `LICENSE` 发布。YOLACT++、VisTR、DCNv2、DTAK/ACA 等第三方实现的
许可证和归属见 `NOTICE` 及对应模型目录。
