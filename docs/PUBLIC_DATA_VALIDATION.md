# 公开数据验收

## 当前运行

2026-08-28 在服务器 `4090D`、环境 `/home/miniconda3/envs/sbea` 完成了
`rec11` 的 4 相机、30 FPS、900 帧、2 只鼠、16 个关键点的纯 Python NPZ
回放链路。运行配置为：

```text
/home/wk_workspace/code/SBeA/configs/public_rec11_replay_npz.yaml
```

输入数据和模型位于：

```text
/mnt/nas/rat_analyze/SBeA/SBeA/data/public_data/
```

本次完整输出位于：

```text
/mnt/nas/rat_analyze/SBeA/SBeA/outputs/public_rec11_full_e2e/
```

运行命令：

```bash
ssh 4090D 'cd /home/wk_workspace/code/SBeA && \
  /home/miniconda3/envs/sbea/bin/python -u scripts/run_pipeline.py \
  --config configs/public_rec11_replay_npz.yaml --device cuda:0'
```

该配置回放已经验收过的 SAM3+DLC3 外部产物，因此不会重复运行分割和姿态模型，
但会校验输入内容指纹并重新生成本项目输出和可视化。

## 阶段结果

| 阶段 | 状态 | 主要输出 |
| --- | --- | --- |
| `preflight` | 通过 | `preflight_summary.json` |
| `sync_check` | 通过 | `sync_summary.json`、`sync_diagnostics.npz` |
| `segmentation` | 通过（外部输入） | 四路 mask JSON、`visualizations/camera-*_segmentation_overlay.mp4` |
| `pose2d` | 通过（外部输入） | 四路 `camera-*/dlc_video_poses.npz`、姿态叠加视频 |
| `reconstruction` | 通过 | `rec11-public-{raw3d,rot3d,id3d,reconstruction}.npz` |
| `identity` | 通过 | `rec11-public-model-id3d.npz`、身份 CSV |
| `quality_report` | 通过 | 重投影诊断图、`quality_report.json` |
| `social_features` | 通过 | `social_features.npz` |
| `behavior_l1` | 通过 | 三种 L1 NPZ、`l1_segments.csv` |
| `behavior_l2_init` | 通过 | 三种初始 L2 NPZ |
| `behavior_l2_aca` | 通过 | 三种 L2 NPZ、`l2_segments.csv` |
| `behavior_map` | 通过 | DTAK、UMAP、聚类 CSV、行为图 |
| `behavior_consensus` | 未通过质量门禁 | 共识标签、共分配矩阵、共识图和 `behavior_consensus_summary.json` 已保留 |

所有通过阶段均在对应目录写有 `status.json`。共识阶段虽然生成了完整数值和图像
产物，但由于门禁失败没有写成功状态，不能把它记为最终通过。

## 实测指标

三维重建和质量报告：

- 坐标形状 `900 x 2 x 16 x 3`，NaN/Inf 为 `0`。
- 平均重投影误差 `11.5070 px`，中位数 `8.9078 px`，P95 `30.0939 px`。
- 平均有效视角数 `3.3166`，身份修正后的身份切换帧为 `0`。
- 质量报告所有硬失败项均为空；相机 0、1、2 的 P95 仅产生警告。

行为共识（9 个随机种子 `43,44,46,47,48,49,50,52,55`）：

- 共识簇数量为 `3`，行为模块数量为 `81`。
- 平均成员帧级 ARI `0.490265`，门槛 `0.5`，未通过。
- 最低留一法共识 ARI `0.920853`，门槛 `0.9`，通过。
- 因平均成员 ARI 未通过，本次不能宣称行为共识稳定，也不能宣称 SAM3+DLC3
  整体超过原始 SBeA。

## 可视化入口

分割和姿态视频：

```text
/mnt/nas/rat_analyze/SBeA/SBeA/outputs/public_rec11_full_e2e/stages/segmentation/visualizations/
/mnt/nas/rat_analyze/SBeA/SBeA/outputs/public_rec11_full_e2e/stages/pose2d/visualizations/
```

三维和行为图：

```text
/mnt/nas/rat_analyze/SBeA/SBeA/outputs/public_rec11_full_e2e/stages/quality_report/
/mnt/nas/rat_analyze/SBeA/SBeA/outputs/public_rec11_full_e2e/stages/behavior_map/
/mnt/nas/rat_analyze/SBeA/SBeA/outputs/public_rec11_full_e2e/stages/behavior_consensus/
```

## 环境限制

本次回放没有重新执行原始 VisTR/YOLACT++ 分割推理。服务器当前环境报告其 DCN
扩展缺少 `_C`/`_ext`，且没有 `nvcc`，所以使用已验收的 SAM3 分割 JSON 作为外部
输入。原始项目 `/home/wk_workspace/code/SBeA_SAM` 未修改。

## 纯 Python 数据约定

当前活动链路不读取或写出 MAT。标定、三维坐标、身份、姿态和社会特征均使用 NPZ；
CSV/JSON/PNG/MP4 只用于表格、元数据和可视化。代码目录是
`/home/wk_workspace/code/SBeA`，数据和输出目录分别是：

```text
/mnt/nas/rat_analyze/SBeA/SBeA/data/public_data
/mnt/nas/rat_analyze/SBeA/SBeA/outputs
```

## 重新运行

```bash
conda activate sbea
cd /home/wk_workspace/code/SBeA
python scripts/run_pipeline.py \
  --config configs/public_rec11_replay_npz.yaml \
  --device cuda:0
```

需要从原始视频重新运行分割/姿态时，应先准备可用的模型权重和对应 CUDA 扩展，
再使用 `configs/public_rec11.yaml`；缺少扩展时请继续使用外部输入回放配置。
