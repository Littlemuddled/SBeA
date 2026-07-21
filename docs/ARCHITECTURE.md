# 工程架构

## 顶层目录

```text
SBeA/
├── sbea/                    # 推理、三维和行为算法包
├── training/                # 独立训练工程，不进入 wheel
├── scripts/                 # 薄命令行入口
├── tests/
│   ├── unit/
│   ├── integration/
│   └── e2e/
├── configs/
├── docs/
├── local/                   # Git 忽略
└── pyproject.toml
```

## `sbea` 包

| 模块 | 职责 |
| --- | --- |
| `sbea.data` | 视频、标定和配置预检 |
| `sbea.models` | VisTR、YOLACT++ 和姿态检查点契约 |
| `sbea.segmentation` | 实例分割、RLE 输出和跨帧实例排序 |
| `sbea.pose` | 掩码裁剪和 DeepLabCut 推理 |
| `sbea.identity` | EfficientNet 推理和身份连续性修正 |
| `sbea.multiview` | 多视角同步与几何工具 |
| `sbea.reconstruction` | 跨视角匹配、三角化、地面校正和 MAT/NPZ 输出 |
| `sbea.behavior` | 行为切分、聚类、共识聚类和图谱 |
| `sbea.visualization` | 各阶段图片、视频和行为审阅材料 |
| `sbea.monitoring` | PID、CPU、内存、GPU、显存和耗时采样 |
| `sbea.pipeline` | 推理链路编排、断点恢复和产物契约 |

模型结构属于推理包，因为加载权重时必须实例化相同网络；优化器、数据增强、训练
循环、训练数据构建和模型选择属于顶层 `training/`，不会打入生产 wheel。

## `training` 工程

```text
training/
├── common/                  # 调度、检查点、初始化、蒸馏和训练曲线
├── datasets/                # YOLACT、COCA、DLC 和 ReID 数据构建
├── segmentation/            # YOLACT++、VisTR 训练
├── pose/                    # DeepLabCut 训练
├── reid/                    # EfficientNet-B4 训练
├── evaluation/              # 独立验证和模型选择
├── pipeline.py              # 训练阶段实现
└── runner.py                # 训练编排入口
```

训练产物必须通过显式模型清单交给推理配置，不能让推理阶段猜测“最新文件”。模型
清单至少包含架构、权重哈希、类别顺序、关键点顺序、输入尺寸、归一化参数、训练
配置和验证指标。

## 阶段状态

每个阶段写独立目录和 `status.json`。状态只在以下条件全部成立后写成功：

1. 子进程返回 0。
2. 摘要 JSON 存在且字段、帧数、动物数和关键点数正确。
3. 摘要声明的全部文件存在且非空。
4. 数值数组无未允许的 NaN/Inf。
5. 必需图片或视频存在且能够解码。
6. 配置的质量阈值全部通过。

断点恢复会重新校验已有产物和输入内容指纹，输入文件在原路径被替换时不会错误
复用旧结果。

## 数据流

```text
配置和视频
  -> preflight
  -> sync_check
  -> segmentation
  -> pose2d
  -> reconstruction
  -> identity
  -> quality_report
  -> social_features
  -> behavior_l1
  -> behavior_l2_init
  -> behavior_l2_aca
  -> behavior_map
  -> behavior_consensus
```

行为阶段使用精确的最大累计相似度 DTAK 递推，不以普通 DTW 替代。UMAP 和聚类
随机种子写入配置与产物摘要，最终类别是无监督簇，需要人工查看视频后赋予语义名。

## 配置原则

- 相机、动物、FPS、同步偏移、关键点、骨架和 ROI 都来自 YAML。
- 路径在运行前解析为绝对路径并检查存在性。
- 训练与推理使用同一类别和关键点顺序。
- GPU 设备由 `--device` 或配置指定。
- 大文件不进入仓库，全部写到 NAS。
- `scripts/` 只导入模块并调用 `main()`，便于 IDE 调试和单元测试。
