# 自定义多视角老鼠数据完整教程

本教程覆盖数据准备、标定、标注、训练、验证、模型交付、端到端推理、三维质量
检查、行为聚类和人工命名。第一次接入时按阶段运行，不要直接启动全量长任务。

## 1. 建立 NAS 目录

为每个实验建立独立项目名，例如 `colony_a`：

```text
/mnt/nas/rat_analyze/SBeA/SBeA/
├── data/public_data/colony_a/
│   ├── raw/
│   ├── calibration/
│   ├── annotations/
│   └── splits/
├── data/public_data/models/colony_a/
│   ├── segmentation/
│   ├── pose/
│   └── reid/
├── cache/colony_a/
├── outputs/colony_a/
└── logs/colony_a/
```

不要把视频、权重、NPZ 或训练缓存放进代码仓库。

## 2. 准备多视角视频

每个录像会话应满足：

- 所有相机覆盖同一时间段。
- FPS 恒定，并记录真实 FPS，不能只相信文件名。
- 每路视频分辨率固定。
- 相机、镜头、焦距和场地在同一标定周期内保持不变。
- 文件名包含会话、相机和日期，不把动物身份作为唯一索引。
- 原始视频只读保存；裁剪、重编码和同步后视频写到新目录。

推荐布局：

```text
raw/session_001/camera_top.mp4
raw/session_001/camera_front.mp4
raw/session_001/camera_left.mp4
raw/session_001/camera_right.mp4
```

为每路相机记录 `sync_offset_frames`。正值表示该相机从更靠后的源帧开始读取。同步
偏移必须由闪光、硬件触发或可验证运动信号确定，不能根据最终三维效果反向随意调参。

## 3. 相机标定

推荐使用 OpenCV YAML，每台相机至少提供：

- `K`：`3 x 3` 内参矩阵。
- `R`：`3 x 3` 世界到相机旋转矩阵。
- `t`：长度为 3 的平移向量。
- `dist_coeffs`：径向和切向畸变参数。

示例：

```yaml
cameras:
  camera_top:
    K: [[1200.0, 0.0, 960.0], [0.0, 1200.0, 540.0], [0.0, 0.0, 1.0]]
    R: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    t: [0.0, 0.0, 1500.0]
    dist_coeffs: [-0.04, 0.01, 0.0, 0.0, 0.0]
```

标定后至少检查：

1. 每台投影矩阵秩为 3。
2. 相机中心有限且互不重合。
3. 标定板独立验证点的平均和 P95 重投影误差。
4. 长度单位与 `arena.size_mm` 一致。
5. YAML 相机名称与配置的 `dataset.cameras[].name` 一致。

## 4. 创建配置

```bash
cp configs/custom_dataset.example.yaml configs/colony_a.yaml
```

至少修改以下字段：

- `project.output_dir`、`project.cache_dir`
- `dataset.fps`、`frame_start`、`frame_stop`
- `dataset.animal_count`、`animal_ids`
- 所有相机名称、视频、标定索引和同步偏移
- `calibration.path` 与 `calibration.format`
- `pose.keypoints` 与 `pose.skeleton`
- 场地尺寸、地面关键点和 ROI
- 三个模型路径
- 训练数据源、训练预算和验证会话

动物 ID、ReID 输出节点和 `identity.class_names` 的顺序必须完全一致。关键点名称、
DLC bodyparts、三维输出列顺序和骨架连接也必须完全一致。

先做结构检查：

```bash
python scripts/run_pipeline.py \
  --config configs/colony_a.yaml \
  --validate-only
```

再做真实文件预检和同步检查：

```bash
python scripts/run_pipeline.py \
  --config configs/colony_a.yaml \
  --stages preflight,sync_check \
  --device cuda:0
```

必须查看输出中的视频首帧、分辨率、FPS、同步相关曲线和标定摘要。

## 5. 数据集划分原则

按完整录像会话划分 `train/val/test`，禁止从同一连续视频随机抽帧后分到不同集合。
否则背景、光照、动物姿态和相邻帧会造成严重泄漏。

建议：

- `train`：多个日期、光照和场地状态。
- `val`：独立会话，用于早停、超参数和模型选择。
- `test`：完全冻结后只评估一次。
- 每个 split 都覆盖全部动物身份。
- ReID 的同一只鼠必须在不同会话中同时具有训练和验证样本。

把划分写入清单并保存文件 SHA-256。任何视频或标注被原地替换后必须生成新的数据
版本，不能继续复用旧验证报告。

## 6. 实例分割标注与训练

开始任何训练阶段前，先把 YAML 中的 `training.enabled` 改为 `true`。推理配置保持
`false`，可以避免批量推理时误启动训练。

### 6.1 标注

在每个训练会话中均匀抽取帧，覆盖：

- 两鼠分离、接触和严重遮挡。
- 场地边缘、食槽、水嘴和反光区域。
- 不同身体朝向、速度和光照。
- 每只鼠完整可见和局部出画。

每一帧都必须标出全部可见实例。推荐先用已有 YOLACT++ 生成伪标签，再人工逐帧
修正；没有可靠初始模型时直接人工标注。空掩码、实例数变化和相互覆盖的错误掩码
必须在训练前修复。

### 6.2 YOLACT++

配置 `training.yolact.labels_json` 后运行：

```bash
python scripts/train.py \
  --config configs/colony_a.yaml \
  --stages yolact_dataset,yolact_train \
  --device cuda:0
```

从头训练时设置 `random_model_initialization: true`，并按需要配置 ImageNet 骨干；微调
时设置 `training_initial_checkpoint`。初始化、恢复和从头训练必须且只能选一种。

独立验证：

```bash
python scripts/evaluate.py yolact \
  --checkpoint /mnt/nas/rat_analyze/SBeA/SBeA/data/public_data/models/colony_a/segmentation/yolact.pth \
  --image-root /mnt/nas/rat_analyze/SBeA/SBeA/data/public_data/colony_a/splits/segmentation/val/images \
  --annotation /mnt/nas/rat_analyze/SBeA/SBeA/data/public_data/colony_a/splits/segmentation/val/instances.json \
  --output-root /mnt/nas/rat_analyze/SBeA/SBeA/outputs/colony_a/evaluation/yolact \
  --device cuda:0
```

查看 COCO AP、匹配 IoU、漏检帧、实例数分布和预测拼图。

### 6.3 COCA 与 VisTR

COCA 源清单中的每个会话只能属于一个 split。示例结构：

```json
{
  "sources": [
    {
      "name": "session_001",
      "split": "train",
      "video": "/mnt/nas/rat_analyze/SBeA/SBeA/data/public_data/colony_a/raw/session_001/camera_top.mp4",
      "segmentation_json": "/mnt/nas/rat_analyze/SBeA/SBeA/data/public_data/colony_a/annotations/session_001_top.json",
      "video_start_frame": 0,
      "segmentation_start_index": 0,
      "source_frame_count": 3000,
      "valid_ranges": [[0, 3000]],
      "sampling": "random",
      "clip_lengths": [9],
      "random_seed": 42
    }
  ]
}
```

分别为 `train`、`valid`、`test` 提供独立会话，然后运行：

```bash
python scripts/train.py \
  --config configs/colony_a.yaml \
  --stages coca_dataset,vistr_train \
  --device cuda:0
```

训练 VisTR 前先独立复核全部 COCA JPEG、RLE、bbox、诊断 NPZ 和预览媒体：

```bash
python scripts/evaluate.py coca \
  --dataset-root /mnt/nas/rat_analyze/SBeA/SBeA/outputs/colony_a/training/coca_dataset \
  --output-root /mnt/nas/rat_analyze/SBeA/SBeA/outputs/colony_a/evaluation/coca
```

VisTR 的每帧 query 数由 `dataset.animal_count` 设置。动物数变化时必须重新训练，不能
只修改推理配置。训练使用混合精度或较大 batch 前，先用一个 batch 做前向、反向和
检查点恢复测试。

验证：

```bash
python scripts/evaluate.py vistr \
  --checkpoint /mnt/nas/rat_analyze/SBeA/SBeA/data/public_data/models/colony_a/segmentation/vistr.pth \
  --dataset-root /mnt/nas/rat_analyze/SBeA/SBeA/data/public_data/colony_a/splits/vistr \
  --split valid \
  --output-root /mnt/nas/rat_analyze/SBeA/SBeA/outputs/colony_a/evaluation/vistr \
  --device cuda:0
```

重点检查遮挡恢复、实例交换、空掩码、匹配 IoU/Dice 和完整验证视频。

## 7. 二维姿态标注与训练

先用分割掩码生成单鼠裁剪和初始关键点，再在 DeepLabCut 标注工具中人工校正。
训练 NPZ 的契约为：

- `keypoints`：`(frame, instance, keypoint, 3)`，最后一维为 `x,y,score`。
- `crop_boxes`：`(frame, instance, 4)`，顺序为 `x1,y1,x2,y2`。
- `keypoint_names`：长度为关键点数的字符串数组。

创建训练工程并训练：

```bash
python scripts/train.py \
  --config configs/colony_a.yaml \
  --stages dlc_dataset,dlc_train \
  --device cuda:0
```

`dlc_dataset` 生成的预测标签只能作为初始标注，必须人工检查并修正后才可用于科研
训练。验证命令：

```bash
python scripts/evaluate.py pose \
  --config /mnt/nas/rat_analyze/SBeA/SBeA/data/public_data/colony_a/dlc/project/config.yaml \
  --output-root /mnt/nas/rat_analyze/SBeA/SBeA/outputs/colony_a/evaluation/pose \
  --gpu 0
```

用验证集像素误差选择快照，不按训练损失最低点直接决定。必须同时查看低置信关键点、
肢体左右混淆、尾部关键点和遮挡样本拼图。

## 8. 身份识别数据与训练

ReID 数据必须来自已知身份的单鼠会话，或经过可靠人工确认。每个 session 在 YAML 中
明确写入动物 ID、split、各相机视频和分割 JSON。一个连续 session 不能跨 split。

```yaml
training:
  reid:
    sessions:
      - name: mouse01_train_day1
        animal_id: mouse_01
        split: train
        cameras:
          top:
            video: /mnt/nas/rat_analyze/SBeA/SBeA/data/public_data/colony_a/reid/mouse01/day1/top.mp4
            segmentation_json: /mnt/nas/rat_analyze/SBeA/SBeA/data/public_data/colony_a/reid/mouse01/day1/top.json
            video_start_frame: 0
            segmentation_start_index: 0
```

数据构建和训练：

```bash
python scripts/train.py \
  --config configs/colony_a.yaml \
  --stages reid_dataset,reid_manifest,reid_train \
  --device cuda:0
```

独立验证：

```bash
python scripts/evaluate.py reid \
  --checkpoint /mnt/nas/rat_analyze/SBeA/SBeA/data/public_data/models/colony_a/reid/best.pt \
  --manifest /mnt/nas/rat_analyze/SBeA/SBeA/data/public_data/colony_a/reid/manifest.csv \
  --split val \
  --output-root /mnt/nas/rat_analyze/SBeA/SBeA/outputs/colony_a/evaluation/reid \
  --device cuda:0
```

必须检查总体 Top-1、每只鼠准确率、混淆矩阵、错误样本拼图和跨日期/距离域偏移。
类别数和类别顺序必须与 `identity.class_names` 完全一致。

## 9. 冻结并交付模型

统一训练入口会在每个模型阶段自动生成并重新校验 `model_manifest.json`。训练目录为：

```text
outputs/colony_a/training/yolact_model/model_manifest.json
outputs/colony_a/training/vistr_model/model_manifest.json
outputs/colony_a/training/reid_model/model_manifest.json
outputs/colony_a/training/dlc_model/model_manifest.json
```

冻结模型目录不要只放一个权重文件。至少保存：

```text
models/colony_a/model_bundle/
├── segmentation.pth
├── pose/                    # DLC snapshot 及 pose_cfg
├── reid.pt
├── model_manifest.json
├── training_config.yaml
└── evaluation/
```

自动生成的清单已记录权重 SHA-256、架构、动物 ID、类别顺序、关键点、相机顺序、
输入尺寸、归一化、训练摘要和生成时间。复制到冻结目录后再次核对哈希；冻结后修改
类别或关键点必须训练新模型版本，不能原地覆盖。

把配置的 `models.segmentation`、`models.pose` 和 `models.identity` 指向冻结目录。

## 10. 分阶段端到端推理

```bash
python scripts/run_pipeline.py --config configs/colony_a.yaml --device cuda:0 \
  --stages preflight,sync_check

python scripts/run_pipeline.py --config configs/colony_a.yaml --device cuda:0 \
  --stages segmentation

python scripts/run_pipeline.py --config configs/colony_a.yaml --device cuda:0 \
  --stages pose2d

python scripts/run_pipeline.py --config configs/colony_a.yaml --device cuda:0 \
  --stages reconstruction,identity,quality_report

python scripts/run_pipeline.py --config configs/colony_a.yaml --device cuda:0 \
  --stages social_features,behavior_l1,behavior_l2_init,behavior_l2_aca,behavior_map,behavior_consensus
```

每一步结束后先查看图片和视频，再进入下一步。重点检查：

- 分割是否漏鼠、粘连或交换实例。
- 关键点是否落在身体上，左右肢体是否互换。
- 重投影点是否与二维测量重合。
- 三维骨架是否跳跃、翻转或穿过地面。
- 身份是否在接触和遮挡后交换。
- 行为切片边界是否与可见动作变化一致。

全部阶段通过后再运行统一命令：

```bash
python scripts/run_monitored.py \
  --project-root /home/wk_workspace/code/SBeA \
  --config configs/colony_a.yaml \
  --output-root /mnt/nas/rat_analyze/SBeA/SBeA/outputs/colony_a \
  --device cuda:0
```

## 11. 三维验收

必须确认：

- `raw3d.npz`、`rot3d.npz`、`id3d.npz` 均存在且非空。
- 帧数、动物数和关键点数与配置一致。
- NaN 比例不超过阈值。
- 平均、P95、逐相机和最差帧重投影误差通过门禁。
- 身份映射每帧是一一对应。
- 最大关键点跳跃和骨长在场地尺度内合理。
- 最差帧重投影图和三维骨架视频能够正常解码。

标定误差、同步误差、二维姿态误差和跨视角身份匹配都会影响三维结果。不要通过放宽
重投影阈值掩盖上游问题。

## 12. 行为切分、聚类和命名

行为阶段从带身份三维轨迹构建社会特征，先做 L1 切分，再做 ACA L2 切分，对 L2
模块计算 DTAK，相似度嵌入后完成聚类和转移图。更换动物群、场地或采样频率后应重新
拟合行为空间，不能默认沿用另一个实验的簇中心。

最终聚类是无监督编号，不是行为语义。导出审阅视频：

```bash
python scripts/export_behavior_review.py \
  --run-root /mnt/nas/rat_analyze/SBeA/SBeA/outputs/colony_a
```

先查看每个 `cluster_*_montage.mp4`，再查看簇内的 `module_*.mp4`。在
`review_index.csv` 的 `suggested_behavior_name` 和 `notes` 中记录人工名称、排除条件
和不确定样本。命名完成后应保存独立的 `behavior_label_map.csv/json`，不要覆盖原始无
监督 cluster ID。

## 13. 批量推理

每个会话一个 YAML，将绝对路径写入列表文件：

```text
/home/wk_workspace/code/SBeA/configs/colony_a_session01.yaml
/home/wk_workspace/code/SBeA/configs/colony_a_session02.yaml
```

然后运行：

```bash
python scripts/batch.py \
  --config-list /mnt/nas/rat_analyze/SBeA/SBeA/data/public_data/colony_a/session_configs.txt \
  --device cuda:0
```

默认串行使用同一 GPU，避免多个 VisTR/DLC 任务争抢显存。失败时保留日志并返回非零；
修复后使用原配置恢复，输入内容发生变化时使用新的输出目录。

## 14. 结果归档

每次正式训练和推理至少归档：

- 完整 YAML 和 Git commit。
- 数据、标注和模型 SHA-256。
- stdout/stderr 日志、PID、开始/结束时间。
- GPU 型号、驱动、CUDA、PyTorch、TensorFlow 和 DLC 版本。
- 每个模型的验证指标与可视化。
- 三维质量报告。
- 行为参数、随机种子、聚类稳定性和人工命名表。

任何失败实验不得用空文件或手写成功状态替代。只有验证数据、数值产物和可视化三者
同时通过，才视为该阶段完成。
