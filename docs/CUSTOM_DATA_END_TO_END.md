# 自定义多视角老鼠数据：训练、验证、推理和行为聚类全链路教程

这份教程用于数据到手后的正式接入。当前无需真实自有数据即可阅读和准备配置；
示例命令沿用公开 rec11 已验证的 Python 工程。详细算法差异和复现实测数字见
`docs/SBEA_REPRODUCTION.md`，参数字段全集见 `configs/custom_dataset.example.yaml`。

## 1. 最终链路和验收原则

完整链路为：

```text
视频/标定
  → 预检与同步
  → YOLACT++ 伪标签和人工修正
  → COCA 遮挡数据
  → VisTR 实例分割/跟踪训练
  → DeepLabCut 关键点训练
  → EfficientNet-B4 身份训练
  → 多视角实例匹配与鲁棒三角化
  → 时序身份连续性修正
  → 社会特征
  → L1 UMAP/KMeans 切分
  → 官方 DTAK + ACA L2 切分
  → UMAP/密度聚类/行为图谱
```

每一步同时验收三类结果：

- 数据：JSON/CSV/NPZ/MAT 内容非空、维度正确、无非法 NaN/Inf；
- 指标：精度、重投影、身份交换、聚类稳定性达到验证集标准；
- 可视化：至少一张 PNG 或一个 MP4 能由人直接查看。

自动模型预测不能当作最终真值。分割、关键点、身份和行为语义都需要独立人工验证
集；训练集与验证集必须按录像片段/日期分开，不能随机拆相邻帧造成泄漏。

## 2. 服务器目录规划

不要把大文件放进 Git：

```text
/mnt/nas/rat_analyze/SBeA/
├── data/custom/<dataset>/
│   ├── raw/<session>/<camera>.mp4
│   ├── calibration/<rig>.yaml
│   ├── annotations/segmentation/
│   ├── annotations/pose/
│   └── annotations/identity/
├── datasets/
│   ├── yolact/<dataset>/
│   ├── vistr/<dataset>/
│   ├── dlc/<dataset>/
│   └── reid/<dataset>/
├── models/custom/<dataset>/
├── cache/custom/<dataset>/
├── outputs/custom/<dataset>/<experiment>/
└── logs/custom/<dataset>/
```

原始视频和人工标注建议只读保存。每次训练使用新的实验目录，例如
`vistr/exp_20260717_v01`，不要覆盖官方权重或上一轮 checkpoint。

## 3. 采集数据必须满足的条件

### 3.1 视频

- 至少两个同步视角，推荐 3–4 个；
- 所有相机固定 FPS，优先硬件同步；
- 记录每路相机名称、分辨率、FPS、起始触发和丢帧情况；
- 保留包含接触、交叉、遮挡、快速运动的片段，不能只采容易画面；
- 身份训练另外采每只动物的单鼠、多视角录像，避免把模型预测 ID 当标签。

首批接入只截取 10–30 秒，完整录像通过后再批量运行。

### 3.2 标定

推荐输出 OpenCV YAML，每台相机包含 `K`、`R`、`t`、`dist_coeffs`。这里的
`R,t` 必须是世界坐标到相机坐标：

```yaml
cameras:
  - K: [[800, 0, 640], [0, 800, 480], [0, 0, 1]]
    R: [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    t: [0, 0, 0]
    dist_coeffs: [0.10, -0.03, 0.001, -0.002, 0.0]
```

标定板应覆盖老鼠实际活动体积，而不只是地面中心。独立保留标定板角点的验证集，
报告每台相机平均/P95重投影误差。`calibration_index` 显式绑定视频和相机矩阵，
不要依赖文件名排序猜顺序。

## 4. 创建配置并只做语法检查

在本地 Git 工作区复制模板：

```bash
cp configs/custom_dataset.example.yaml configs/custom_dataset.yaml
```

至少修改：

- `project.name/output_dir/cache_dir`；
- `dataset.fps/frame_start/frame_stop`；
- 每路 `cameras.name/video/calibration_index/sync_offset_frames`；
- `animal_count/animal_ids`；
- `calibration.path/format/use_distortion`；
- `pose.keypoints/skeleton`；
- `arena.size_mm/ground_keypoints/rois`；
- 三类模型 checkpoint；
- 行为中心点、尺度点和参与聚类的坐标。

没有服务器数据时仅检查结构：

```bash
python scripts/run_pipeline.py \
  --config configs/custom_dataset.yaml \
  --device cuda:0 \
  --validate-only \
  --skip-input-existence-check
```

正式运行绝不能使用 `--skip-input-existence-check`。

## 5. 预检、同步和可视化

### 5.1 文件与标定预检

```bash
python scripts/run_pipeline.py \
  --config configs/custom_dataset.yaml \
  --device cuda:0 \
  --stages preflight
```

检查：

- `stages/preflight/preflight_summary.json`；
- `stages/preflight/visualizations/camera_preview_montage.png`；
- 每路分辨率、FPS、有效帧区间；
- 投影矩阵秩为 3，相机中心有限且不重合。

### 5.2 画面同步诊断

```bash
python scripts/run_pipeline.py \
  --config configs/custom_dataset.yaml \
  --device cuda:0 \
  --stages sync_check
```

打开 `synchronization_diagnostics.png`，比较运动信号和相关峰。自动相关只能做诊断；
低纹理或动物静止时峰值不可靠，应以采集触发记录、闪光/LED事件或拍板事件为准。
确认后把整数偏移写入每路 `sync_offset_frames`，重新使用新的输出目录运行预检。

## 6. 分割训练：YOLACT++ → 人工修正 → COCA → VisTR

### 6.1 生成 YOLACT++ 伪标签

把 `training.enabled` 设为 `true`，选择一段包含遮挡的源相机片段：

```yaml
training:
  enabled: true
  source_camera: top
  frame_start: 0
  frame_count: 900
```

运行：

```bash
python scripts/run_pipeline.py \
  --config configs/custom_dataset.yaml \
  --device cuda:0 \
  --stages yolact_pseudo
```

必须观看 `training/yolact_pseudo/yolact_tracks.mp4`，重点抽检接触、交叉、边缘、
食槽遮挡和快速运动。伪标签只作为标注起点；把 RLE JSON 导入标注流程，人工修正
漏分、粘连、身份轨迹断裂和背景误检，再保存为只读 reviewed JSON。

### 6.2 训练 YOLACT++

把 `training.yolact.labels_json` 指向 reviewed JSON：

```bash
python scripts/run_pipeline.py \
  --config configs/custom_dataset.yaml \
  --device cuda:0 \
  --stages yolact_dataset,yolact_train
```

训练/验证应按完整片段分组，不能把同一接触事件的相邻帧拆到两边。至少报告验证集：

- mask AP/IoU；
- 每帧动物数正确率；
- 空 mask 数；
- 接触片段粘连/漏分率；
- 样本拼图和独立视频叠加结果。

### 6.3 构建 COCA 遮挡数据并训练 VisTR

```bash
python scripts/run_pipeline.py \
  --config configs/custom_dataset.yaml \
  --device cuda:0 \
  --stages coca_dataset,vistr_train
```

正式数据 `clip_count` 不能为 1，`clip_stride >= clip_length`，train/valid/test 的源
片段不能重叠。逐张查看 COCA 背景、复制粘贴边界和遮挡前后顺序。VisTR 训练恢复时
设置 `resume_checkpoint`，不要同时保留 `initial_checkpoint`。

独立验证命令使用新输出目录，把 `models.segmentation.checkpoint` 指向训练权重，只运行
`segmentation`。观看每相机 `*_segmentation_overlay.mp4`，再统计验证集 mask IoU、
轨迹连续率、实例数和空 mask。

## 7. DeepLabCut 关键点训练和验证

先用现有分割得到 crop 和初始关键点：

```bash
python scripts/run_pipeline.py \
  --config configs/custom_dataset.yaml \
  --device cuda:0 \
  --stages segmentation,pose2d
```

将 `training.dlc.pose_npz` 指向初始结果，生成 DLC 工程：

```bash
python scripts/run_pipeline.py \
  --config configs/custom_dataset.yaml \
  --device cuda:0 \
  --stages dlc_dataset
```

必须人工修正关键点。标注集要覆盖每台相机、每只鼠、背向/侧向、接触遮挡、图像边缘
和不同光照。`pose.keypoints` 的顺序必须与 DLC bodyparts 和模型输出顺序完全一致。

GPU 训练：

```bash
python scripts/run_pipeline.py \
  --config configs/custom_dataset.yaml \
  --device cuda:0 \
  --stages dlc_train
```

独立验证至少报告：

- 像素平均误差、PCK 和低置信比例；
- 每个关键点而非只报总体平均；
- 每相机误差；
- `*_pose_overlay.mp4` 中骨架是否连接到正确动物；
- 接触区、尾部和四肢的失败样例拼图。

## 8. EfficientNet-B4 身份训练和验证

为每只动物采单鼠多视角录像，使用与正式推理完全相同的 mask crop 规则。目录结构：

```text
reid/my_dataset/
├── train/mouse_01/*.jpg
├── train/mouse_02/*.jpg
├── val/mouse_01/*.jpg
└── val/mouse_02/*.jpg
```

不同日期/视频进入不同 split；禁止随机拆同一连续片段。生成 manifest 并训练：

```bash
python scripts/run_pipeline.py \
  --config configs/custom_dataset.yaml \
  --device cuda:0 \
  --stages reid_manifest,reid_train
```

`identity.class_names` 必须原样复制训练 summary 的类别顺序。验证集需同时包含单鼠分类
和多鼠接触片段，报告：分类准确率、混淆矩阵、逐只动物 recall、重复身份帧、身份切换
帧和 3D 中心跳跃。时序 Viterbi 参数只能在带人工身份真值的交叉/接触片段上选择。

## 9. 10–30 秒逐阶段推理

先把 `frame_stop = frame_start + 300~900`，每次只增加一个阶段：

```bash
python scripts/run_pipeline.py --config configs/custom_dataset.yaml --device cuda:0 --stages preflight,sync_check
python scripts/run_pipeline.py --config configs/custom_dataset.yaml --device cuda:0 --stages segmentation
python scripts/run_pipeline.py --config configs/custom_dataset.yaml --device cuda:0 --stages pose2d
python scripts/run_pipeline.py --config configs/custom_dataset.yaml --device cuda:0 --stages reconstruction
python scripts/run_pipeline.py --config configs/custom_dataset.yaml --device cuda:0 --stages identity
python scripts/run_pipeline.py --config configs/custom_dataset.yaml --device cuda:0 --stages quality_report
```

不要在同一个 `output_dir` 修改影响结果的配置。参数变化时复制 YAML 并创建新输出目录；
manifest 会拒绝把不同配置或不同外部输入混在旧结果里。

## 10. 多视角匹配、3D 和身份验收

重建阶段检查：

- `*-raw3d.mat`、`*-rot3d.mat`、`*-id3d.mat`；
- 对应 reconstruction NPZ；
- `reconstruction_3d_top_view.mp4`；
- `reconstruction_trajectory.png`；
- 每相机平均/P95重投影误差；
- 有效/内点视角数量、mapping 切换和 3D 跳跃。

先用 `linear` 忠实基线，再单独实验 `robust_subset`。鲁棒阈值必须用人工复核的
2D/3D 验证片段扫描，不能照抄公开 rec11 的 45 px。

身份阶段检查 `predid.csv/corrpredid.csv/identity_predictions.npz/*-model-id3d.mat`、
`identity_3d_top_view.mp4` 和 `identity_timeline.png`。没有人工身份真值时只能报告连续性，
不能把“轨迹更平滑”写成“身份更准确”。

## 11. 社会行为切分、DTAK、聚类和图谱

3D/身份通过后运行：

```bash
python scripts/run_pipeline.py \
  --config configs/custom_dataset.yaml \
  --device cuda:0 \
  --stages social_features,behavior_l1,behavior_l2_init,behavior_l2_aca,behavior_map
```

阶段含义：

1. `social_features`：中心化姿态、速度和动物间距离；
2. `behavior_l1`：三模态 UMAP/KMeans，得到细粒度边界；
3. `behavior_l2_init`：官方传播式初始化；
4. `behavior_l2_aca`：按官方 DTAK/ACA 递推合并行为模块，segment-DTAK 使用 CUDA；
5. `behavior_map`：模块 DTAK、UMAP、密度聚类和转换图。

短片段只用于工程检查，不能用 30 秒的聚类数解释正式行为。正式建图应使用足够长、
覆盖多种社会情境的训练录像，并在留出录像上检查：

- 聚类重复运行稳定性和不同随机种子一致性；
- 各簇样本数、持续时间和跨 session 分布；
- 行为图谱节点/边是否由极少样本支配；
- 每簇随机抽取视频片段，由行为学人员盲法命名；
- 无法一致命名的簇保留为未定义，不强行赋予语义。

必须打开：

- `social_feature_diagnostics.png`；
- `l1_embeddings_and_timelines.png`；
- `l2_initialization_diagnostics.png`；
- `l2_aca_segmentation_and_objectives.png`；
- `behavior_atlas.png`、`behavior_graph.png` 和总览图。

## 12. 完整配置运行、长任务和断点续跑

短片段验收后，复制为正式配置，设置完整帧范围和新的输出目录：

```bash
python scripts/run_pipeline.py \
  --config configs/custom_dataset.full.yaml \
  --device cuda:0
```

服务器长任务：

```bash
nohup scripts/run_pipeline_nohup_job.sh \
  configs/custom_dataset.full.yaml cuda:0 \
  /mnt/nas/rat_analyze/SBeA/logs/custom/my_dataset/full_v01 \
  >/dev/null 2>&1 &
```

启动器保存 `.log/.pid/.status` 并拒绝同日志前缀的重复活动 PID。不要杀其他人的 GPU
进程。中断后使用同一命令；resume 会核对配置指纹、外部输入内容、阶段摘要、数值文件
和可视化 manifest 后再跳过。

## 13. 多 session 批量推理

每个 session 使用独立 YAML 和 output_dir，列表文件一行一个配置：

```text
configs/sessions/session_001.yaml
configs/sessions/session_002.yaml
configs/sessions/session_003.yaml
```

顺序占用一张 GPU：

```bash
python scripts/run_batch_pipeline.py \
  --config-list configs/sessions/list.txt \
  --device cuda:0 \
  --output-summary /mnt/nas/rat_analyze/SBeA/logs/custom/my_dataset/batch_summary.json
```

批处理默认遇错停止；只有明确需要收集所有失败时才使用 `--continue-on-error`。最终汇总
不能替代逐 session 的质量报告和视频抽检。

## 14. 最终验收清单

### 数据和模型

- [ ] 原视频、标定、人工标注和 split 清单只读归档；
- [ ] YOLACT/VisTR/DLC/ReID 有训练、恢复训练和独立验证记录；
- [ ] 类别、关键点、相机和动物顺序写入配置并与 checkpoint 一致；
- [ ] 所有大文件位于 NAS，Git 中只有代码/配置/文档。

### 推理

- [ ] 每路 `rawresult/correctedresult` 实例数恒定；
- [ ] 每路姿态帧数、动物数、关键点数正确；
- [ ] `raw3d/rot3d/id3d` 与 NPZ 形状一致且 NaN 比例达标；
- [ ] 重投影、跳跃、骨长和身份交换通过人工设定门禁；
- [ ] 每个阶段的 visualization manifest 和 PNG/MP4 非空。

### 行为

- [ ] 社会特征维度与动物对顺序正确；
- [ ] L1/L2 覆盖全部帧，无空段；
- [ ] ACA 设备和收敛状态写入 summary；
- [ ] DTAK 不是普通 DTW 替代；
- [ ] 行为簇在留出 session 上稳定；
- [ ] 行为语义来自盲法视频复核并保留未定义类。

## 15. 公开数据上的练习命令

在自有数据到手前，可用公开 rec11 练习完整 Python 后半链路并生成全部图：

```bash
python scripts/run_pipeline.py \
  --config configs/official_rec11_30s_external_full_python_robust45.yaml \
  --device cuda:0

python scripts/visualize_pipeline.py \
  --config configs/official_rec11_30s_external_full_python_robust45.yaml \
  --stages all
```

第二条命令会为外部分割和外部姿态结果在当前 output_dir 下建立只读派生预览，不修改
公开数据。打开每个 `stages/<stage>/visualizations/visualization_manifest.json`，即可按
阶段逐项检查所有人类可读产物。

最后用独立验证器实际解码首/中/末视频帧并检查图片不是空白常量：

```bash
python scripts/validate_visual_outputs.py \
  --output-dir /mnt/nas/rat_analyze/SBeA/outputs/custom/my_dataset/full_v01 \
  --required-stages preflight,sync_check,segmentation,pose2d,reconstruction,identity,quality_report,social_features,behavior_l1,behavior_l2_init,behavior_l2_aca,behavior_map \
  --output-json /mnt/nas/rat_analyze/SBeA/outputs/custom/my_dataset/full_v01/visual_validation.json
```

该工具不读取 stage status 代替媒体检查：它逐个限制 manifest 路径不能逃出阶段目录，
检查文件最小字节数，使用 OpenCV 打开每张图，并对每个视频真实解码首帧、中间帧和
末帧。任一媒体损坏、过小或近似纯色都会返回非零。
