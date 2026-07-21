# 自定义多视角老鼠数据：训练、验证、推理和行为聚类全链路教程

这份教程用于数据到手后的正式接入。当前无需真实自有数据即可阅读和准备配置；
示例命令沿用公开 rec11 已验证的 Python 工程。详细算法差异和复现实测数字见
`docs/SBEA_REPRODUCTION.md`，参数字段全集见 `configs/custom_dataset.example.yaml`。

先按 `docs/INSTALLATION.md` 完成可编辑安装。本文保留的
`python scripts/run_pipeline.py` 命令便于未安装时从源码直接调试；安装后可将其等价
替换为更简洁的 `sbea`，批处理、补图和媒体验收分别使用 `sbea-batch`、
`sbea-visualize`、`sbea-validate-visuals`。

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

统一独立评估器会在 GPU 上计算 COCO mask AP 和匈牙利匹配 IoU，并保存真值/预测拼图：

```bash
python scripts/evaluate_yolact_dataset.py \
  --repo /home/wk_workspace/code/SBeA \
  --checkpoint /mnt/nas/rat_analyze/SBeA/experiments/yolact/exp_v01/model_state.pth \
  --image-root /mnt/nas/rat_analyze/SBeA/datasets/my_project/yolact/valid/JPEGImages \
  --annotation /mnt/nas/rat_analyze/SBeA/datasets/my_project/yolact/annotations/instances_valid.json \
  --output-root /mnt/nas/rat_analyze/SBeA/experiments/yolact/exp_v01/evaluation_valid \
  --device cuda:0 --threshold 0.05 --batch-size 8
```

### 6.3 构建 COCA 遮挡数据并训练 VisTR

不要把同一条900帧连续视频按clip随机拆成train/valid/test。正式COCA配置先准备至少三个
完整会话：训练、验证和测试分别来自不同录像，优先使用不同日期、动物组合和光照。每个会话
的RLE必须人工抽检；如果保留YOLACT明确漏检/粘连的帧，在manifest中用半开区间
`valid_ranges`只声明连续可靠区间。

可先对每个会话运行来源挖掘。它不会给失败帧硬凑实例，而是把检测不足、mask交叠过大等
原因写入summary，并生成带红色拒绝标记的完整视频：

```bash
python scripts/run_official_yolact_video.py \
  --repo /home/wk_workspace/code/SBeA \
  --checkpoint /mnt/nas/rat_analyze/SBeA/experiments/yolact/exp_v01/model_state.pth \
  --video /mnt/nas/rat_analyze/SBeA/data/my_project/day01.mp4 \
  --output-dir /mnt/nas/rat_analyze/SBeA/data/my_project/yolact_day01 \
  --start-frame 0 --frame-count 9000 --animal-count 2 \
  --threshold 0.05 --device cuda:0 \
  --source-mining-mode --minimum-valid-fraction 0.8 \
  --minimum-valid-run-length 18 --maximum-source-mask-iou 0.05
```

正式训练仍应人工复核并修正`all_self_mask.json`。创建
`/mnt/nas/rat_analyze/SBeA/configs/my_project.coca_sources.json`，把每个完整会话固定为一个
split。train允许`sampling: with_replacement`；valid/test必须使用`sampling: disjoint`和
不小于最大clip长度的`clip_stride`。可用`clip_length_min/max: 15/18`，也可用
`length_counts: {"15": 497, "16": 488, "17": 482, "18": 533}`固定精确分布。
完整JSON范例见`docs/CUSTOM_DATA_GUIDE.md`的“模型、训练和输出”一节。

YAML只引用这份manifest：

```yaml
training:
  coca:
    category_name: mouse
    source_manifest: /mnt/nas/rat_analyze/SBeA/configs/my_project.coca_sources.json
    background_sample_count: 120
    minimum_visible_mask_fraction: 0.10
    maximum_trajectory_attempts: 16
```

```bash
python scripts/run_pipeline.py \
  --config configs/custom_dataset.yaml \
  --device cuda:0 \
  --stages coca_dataset,vistr_train
```

生成器先按内容SHA-256拒绝重复会话，再从每个完整来源会话均匀采样背景帧，输出
`coca_source_backgrounds.jpg`、`coca_split_preview.jpg`、`coca_train_clip_preview.mp4`、
逐clip轨迹NPZ和YTVOS标注。必须确认背景拼图没有残留动物，并观看复制粘贴边界、
遮挡前后顺序及每只动物的可见mask。VisTR训练恢复时设置`resume_checkpoint`，不要同时
保留`initial_checkpoint`。

模板的忠实训练预算和优化器参数为：

```yaml
training:
  vistr:
    initial_checkpoint: /mnt/nas/rat_analyze/SBeA/models/official/fig2/vistr/checkpoint0014.pth
    resume_checkpoint: null
    epochs: 30
    batch_size: 1
    workers: 8
    learning_rate: 0.0001
    backbone_learning_rate: 0.00001
```

每帧实例数不单独散落配置：统一入口直接读取 `dataset.animal_count`，设置
`num_queries = num_frames × animal_count`并同步matcher `num_out`。作者checkpoint为
9帧×2鼠；三鼠等不同数量从任务权重初始化时只重置query embedding，其余权重严格迁移，
resume禁止改变数量。必须训练出对应动物数的新checkpoint后才能推理，入口会在读取视频前
拒绝checkpoint实例数与配置不一致。

若要求任务头重新初始化而不是从作者任务模型微调，把 `initial_checkpoint` 设为null，
改用 `coco_pretrained_checkpoint` 和只提供网络结构的 `architecture_checkpoint`。这两种
实验必须使用不同输出目录，不能混接断点。统一入口已经实际验证会把两组学习率传给
`train_vistr.py`，无效或非有限学习率会在启动GPU前返回非零。

独立验证命令使用新输出目录，把 `models.segmentation.checkpoint` 指向训练权重，只运行
`segmentation`。观看每相机 `*_segmentation_overlay.mp4`，再统计验证集 mask IoU、
轨迹连续率、实例数和空 mask。

若验证集按 YouTube-VIS 契约组织，可直接覆盖完整 valid/test 视频，得到逐帧CSV、
GT/预测拼图和MP4（尾clip的显式填充不计入指标）：

```bash
python scripts/evaluate_vistr_dataset.py \
  --repo /home/wk_workspace/code/SBeA \
  --checkpoint /mnt/nas/rat_analyze/SBeA/experiments/vistr/exp_v01/checkpoint.pth \
  --dataset-root /mnt/nas/rat_analyze/SBeA/datasets/my_project/ytvis \
  --split valid \
  --output-root /mnt/nas/rat_analyze/SBeA/experiments/vistr/exp_v01/evaluation_valid \
  --device cuda:0
```

正式选模不能只评价最后一个 `checkpoint.pth`。下列命令逐一评价30个epoch，只用valid
排序；候选先达到作者checkpoint在同一自定义valid集上的控制，才会对选中模型和作者模型
各运行一次test，并保存CSV、曲线、GT/预测拼图和MP4：

```bash
python scripts/select_vistr_checkpoint.py \
  --repo /home/wk_workspace/code/SBeA \
  --checkpoint-dir /mnt/nas/rat_analyze/SBeA/experiments/vistr/exp_v01/training \
  --author-checkpoint /mnt/nas/rat_analyze/SBeA/models/official/fig2/vistr/checkpoint0014.pth \
  --dataset-root /mnt/nas/rat_analyze/SBeA/datasets/my_project/ytvis \
  --output-root /mnt/nas/rat_analyze/SBeA/experiments/vistr/exp_v01/selection \
  --device cuda:0 \
  --run-test
```

`selection/selection_report.json` 必须显示 `test_used_for_selection=false`、
`quality_passed=true` 和 `test_evaluation_performed=true`。若valid门禁失败，命令返回2且
拒绝test；此时只能基于valid错误拼图修数据或改模型，不能查看test后调参。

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

作者只发布最终 `snapshot-1030000`，但公开训练预算和当前相机留出复现均使用1,030,000
步。自定义数据默认从DLC标准ImageNet ResNet-50骨干开始，避免把作者任务快照误报为
“从头训练”：

```yaml
training:
  dlc:
    initial_checkpoint_prefix: null
    resume_checkpoint_prefix: null
    default_backbone_initialization: true
    max_iterations: 1030000
    display_iterations: 1000
    save_iterations: 50000
```

`max_iterations` 表示本次训练的绝对目标步数，必须大于恢复checkpoint的绝对步数。恢复时设置
`resume_checkpoint_prefix` 并关闭另外两个初始化来源；本工程会按DLC 2.2的相对调度语义平移
`multi_step`，不能直接把完整绝对计划交给原始DLC恢复入口。以`snapshot-600000`恢复到
1,030,000为例，临时计划为`[[0.002,130000],[0.001,430000]]`；训练摘要会记录原计划、相对计划
和换算后的绝对计划，训练后自动恢复原`pose_cfg.yaml`。恢复后要检查第一条日志的学习率；若从
600,000做一步烟测，目标应写`600001`而不是`1`。使用作者快照迁移时则只设置
`initial_checkpoint_prefix`，且关键点名称、顺序和通道数必须完全一致。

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

DLC 工程使用官方评价口径，默认评价全部标注图但只抽样写拼图，避免产生数万张PNG：

```bash
python scripts/evaluate_dlc_project.py \
  --config /mnt/nas/rat_analyze/SBeA/experiments/dlc/exp_v01/project/config.yaml \
  --output-root /mnt/nas/rat_analyze/SBeA/experiments/dlc/exp_v01/evaluation \
  --gpu 0
```

输出中的 `CombinedEvaluation-results.csv` 是 DLC 官方数值来源；工程同时整理为
`evaluation_summary.json`、像素误差图和 GT/预测关键点拼图。

先把工程设为评价全部快照，再只用内部valid误差选择：

```bash
python scripts/set_dlc_snapshot_index.py \
  --config /mnt/nas/rat_analyze/SBeA/experiments/dlc/exp_v01/project/config.yaml \
  --snapshot-index all

python scripts/evaluate_dlc_project.py \
  --config /mnt/nas/rat_analyze/SBeA/experiments/dlc/exp_v01/project/config.yaml \
  --output-root /mnt/nas/rat_analyze/SBeA/experiments/dlc/exp_v01/evaluation_all \
  --gpu 0

python scripts/select_dlc_checkpoint.py \
  --evaluation-summary /mnt/nas/rat_analyze/SBeA/experiments/dlc/exp_v01/evaluation_all/evaluation_summary.json \
  --config /mnt/nas/rat_analyze/SBeA/experiments/dlc/exp_v01/project/config.yaml \
  --output-root /mnt/nas/rat_analyze/SBeA/experiments/dlc/exp_v01/selection \
  --metric "Test error(px)" \
  --update-config
```

这里DLC历史字段名叫 `Test error(px)`，但它属于工程内部holdout，仍只作为valid选模。
真正的独立日期或留出相机标签必须存为没有进入训练工程的H5，选模完成后只评价一次：

```bash
python scripts/evaluate_dlc_camera_holdout.py \
  --checkpoint-prefix /mnt/nas/rat_analyze/SBeA/experiments/dlc/exp_v01/project/dlc-models/iteration-0/my_mice_pose-trainset80shuffle1/train/snapshot-SELECTED \
  --label-h5 /mnt/nas/rat_analyze/SBeA/datasets/my_project/dlc_test/CollectedData_annotator.h5 \
  --source-project-root /mnt/nas/rat_analyze/SBeA/datasets/my_project/dlc_test \
  --output-root /mnt/nas/rat_analyze/SBeA/experiments/dlc/exp_v01/evaluation_external_test \
  --gpu 0 --crop-size 320 --pcutoff 0.6 \
  --maximum-mean-error-px 10.0
```

最后一个像素门槛必须在看外部test前依据标注分辨率和用途预注册；命令会保存逐关键点
误差、PCK、低置信比例、最差样本拼图和预测CSV，失败时返回2。

## 8. EfficientNet-B4 身份训练和验证

为每只动物采单鼠多视角录像，使用与正式推理完全相同的mask crop规则。推荐直接配置原始
会话，由Python阶段生成以下目录，而不是先手工随机拆图：

```text
reid/my_dataset/
├── train/mouse_01/*.jpg
├── train/mouse_02/*.jpg
├── val/mouse_01/*.jpg
├── val/mouse_02/*.jpg
├── test/mouse_01/*.jpg
└── test/mouse_02/*.jpg
```

不同日期/完整视频进入不同split；禁止随机拆同一连续片段。作者身份训练CSV证明每轮使用
72,000张train和18,016张valid图，约对应每鼠4分钟train和1分钟valid；公开包只有每鼠
四相机30秒，缺少其余约90%训练数据。因此自己的动物必须重新采集单鼠多视角身份视频，
不能把作者A1-A10分类头映射给新动物。先生成只包含train/val的manifest并训练：

```yaml
training:
  reid:
    source_roots: []
    image_size: 224
    frame_stride: 1
    maximum_frames: null
    # 这里只展示一个train会话；完整两鼠×train/val×四相机模板见
    # configs/custom_dataset.example.yaml。每个身份必须有独立train和val会话。
    sessions:
      - name: mouse01_day01_train
        animal_id: mouse_01
        split: train
        cameras:
          top: {video: /data/reid/mouse_01/day01/top.mp4, segmentation_json: /data/reid/mouse_01/day01/top_masks.json}
          front: {video: /data/reid/mouse_01/day01/front.mp4, segmentation_json: /data/reid/mouse_01/day01/front_masks.json}
          left: {video: /data/reid/mouse_01/day01/left.mp4, segmentation_json: /data/reid/mouse_01/day01/left_masks.json}
          right: {video: /data/reid/mouse_01/day01/right.mp4, segmentation_json: /data/reid/mouse_01/day01/right_masks.json}
    initial_checkpoint: null
    resume_checkpoint: null
    imagenet_checkpoint: /mnt/nas/rat_analyze/SBeA/models/backbones/efficientnet-b4-6ed6700e.pth
    random_model_initialization: false
    epochs: 60
    batch_size: 64
    workers: 8
    amp: true
    channels_last: true
    allow_tf32: true
    cudnn_benchmark: true
    prefetch_factor: 4
    checkpoint_every: 5
    learning_rate: 0.0001
    backbone_learning_rate: 0.00001
    weight_decay: 0.0001
    label_smoothing: 0.1
    horizontal_flip: false
    freeze_backbone: false
```

四视角图按固定相机顺序横向拼接，水平翻转会交换相机布局，所以修复基线显式关闭。
RTX 30/40系列建议开启上面的AMP、channels-last、TF32和cuDNN benchmark。公开数据同一轮
实测AMP为29.22秒、FP32为49.90秒，约快1.71倍，峰值显存从15.45GB降到8.36GB。
`batch_size`仍保持64，因此不会为了占满显存而改变有效batch；`checkpoint_every: 5`只降低
含优化器last断点的NAS写盘频率，最终轮和每次valid提升的best仍会保存，异常时最多重跑4轮。
AMP只用于训练前向/反向；每轮valid和best选择固定使用与正式推理相同的FP32 contiguous模型副本，
训练摘要必须写`selection_inference_contract=fp32_contiguous_deployment_v1`。公开数据实测若错误地
用AMP做valid，1,800张图会有213张预测不同并让Top-1虚高约1.28个百分点。每个实验还会生成
`reid_training_curve.png`，不能只看最终一行日志。
`reid_dataset`会对视频/mask做SHA-256、拒绝复制改名后的重复视频、检查每帧每相机恰好一个
单鼠mask、逐张解码裁剪、拒绝旧残留文件，并为每会话保存样本拼图。统一入口已经通过参数
截获和真实合成视频回归，确认这些YAML字段全部到达底层构建器/训练器。运行：

```bash
python scripts/run_pipeline.py \
  --config configs/custom_dataset.yaml \
  --device cuda:0 \
  --stages reid_dataset,reid_manifest,reid_train
```

`identity.class_names` 必须原样复制训练 summary 的类别顺序。验证集需同时包含单鼠分类
和多鼠接触片段，报告：分类准确率、混淆矩阵、逐只动物 recall、重复身份帧、身份切换
帧和 3D 中心跳跃。时序 Viterbi 参数只能在带人工身份真值的交叉/接触片段上选择。

单鼠跨日期/场地验证可直接生成 top1/top3、逐类指标、混淆矩阵和错误样本拼图：

```bash
python scripts/evaluate_reid_manifest.py \
  --checkpoint /mnt/nas/rat_analyze/SBeA/experiments/reid/exp_v01/best_model_state.pt \
  --manifest /mnt/nas/rat_analyze/SBeA/experiments/reid/exp_v01/manifest.csv \
  --split val \
  --output-root /mnt/nas/rat_analyze/SBeA/experiments/reid/exp_v01/evaluation \
  --device cuda:0 --batch-size 64 --workers 8
```

更换GPU、CUDA或PyTorch后可对同一checkpoint运行数值模式探针；正式指标仍取
`fp32_contiguous`，AMP列仅用于诊断：

```bash
python scripts/probe_reid_inference_modes.py \
  --checkpoint /mnt/nas/rat_analyze/SBeA/experiments/reid/exp_v01/best_model_state.pt \
  --manifest /mnt/nas/rat_analyze/SBeA/experiments/reid/exp_v01/manifest.csv \
  --output-dir /mnt/nas/rat_analyze/SBeA/experiments/reid/exp_v01/precision_probe \
  --device cuda:0 --batch-size 64 --workers 8
```

至少建立三个独立输出目录：冻结骨干、`head=1e-4/backbone=1e-5`和更低骨干学习率；
每个候选都用上面的同一valid manifest评价。不能手工挑图，使用通用选择器：

```bash
sbea-reid-select \
  --candidate freeze=/mnt/nas/rat_analyze/SBeA/experiments/reid/freeze/evaluation_valid/evaluation_summary.json \
  --candidate low_backbone=/mnt/nas/rat_analyze/SBeA/experiments/reid/low_backbone/evaluation_valid/evaluation_summary.json \
  --candidate stronger_reg=/mnt/nas/rat_analyze/SBeA/experiments/reid/stronger_reg/evaluation_valid/evaluation_summary.json \
  --minimum-macro-top1 0.90 \
  --output-dir /mnt/nas/rat_analyze/SBeA/experiments/reid/selection
```

选择器要求每个候选有成功训练摘要、完整超参数、同一个valid manifest、相同类别顺序、
非空checkpoint和可解码评价图片。它从接口上不接受test摘要；报告固定写
`test_used_for_selection=false`。`0.90`只是教程示例，正式门槛必须在看test前预注册。

模型冻结后才单独构建test清单并运行一次：

```bash
python scripts/build_reid_manifest.py \
  --source-root /mnt/nas/rat_analyze/SBeA/datasets/my_project/reid \
  --split test \
  --output /mnt/nas/rat_analyze/SBeA/datasets/my_project/reid_test_manifest.csv

CHECKPOINT="$(< /mnt/nas/rat_analyze/SBeA/experiments/reid/selection/selected_checkpoint.txt)"
python scripts/evaluate_reid_manifest.py \
  --checkpoint "$CHECKPOINT" \
  --manifest /mnt/nas/rat_analyze/SBeA/datasets/my_project/reid_test_manifest.csv \
  --split test \
  --split-policy "independent date/arena test; never used for selection" \
  --output-root /mnt/nas/rat_analyze/SBeA/experiments/reid/evaluation_test \
  --device cuda:0 --batch-size 64 --workers 8
```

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

身份阶段检查 `predid.csv/corrpredid.csv/identity_predictions.npz/*-id3d.mat` 和兼容名
`*-model-id3d.mat`。两份MAT必须逐元素一致；标准名是最终带身份3D，不是重建阶段的临时
轨迹。同时检查
`identity_3d_top_view.mp4` 和 `identity_timeline.png`。没有人工身份真值时只能报告连续性，
不能把“轨迹更平滑”写成“身份更准确”。

## 11. 社会行为切分、DTAK、聚类和图谱

3D/身份通过后运行：

```bash
python scripts/run_pipeline.py \
  --config configs/custom_dataset.yaml \
  --device cuda:0 \
  --stages social_features,behavior_l1,behavior_l2_init,behavior_l2_aca,behavior_map,behavior_consensus
```

阶段含义：

1. `social_features`：中心化姿态、速度和动物间距离；
2. `behavior_l1`：三模态 UMAP/KMeans，得到细粒度边界；
3. `behavior_l2_init`：官方传播式初始化；
4. `behavior_l2_aca`：按官方 DTAK/ACA 递推合并行为模块，segment-DTAK 使用 CUDA；
5. `behavior_map`：模块 DTAK、UMAP、密度聚类和转换图。
6. `behavior_consensus`：重复多个官方式单seed图谱并形成确定性共聚类结果。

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

### 11.1 不要只看一张图：跨随机种子稳定性与共识图谱

官方 Mapper 的高层聚类是“精确 DTAK → UMAP → density/watershed”。UMAP布局有随机性，
因此即使L2边界完全相同，不同seed也可能得到不同簇数和转换边界。开发烟测至少使用3个、
可先用5个；正式长记录默认使用15个固定seed重复`behavior_map`。公开27,000帧已经实测
5/9成员最差留一ARI均低于0.9，15成员达到`0.958135`。每个seed必须使用独立输出目录并
保留原始单seed图谱。统一runner可以直接使用以下配置，不需要手工复制中间文件：

```yaml
behavior:
  map:
    random_seed: 42
    frame_neighbors: 199
    module_neighbors: 199
    umap_min_dist: 0.051
    dtak_sigma: 1.0
    density_precision: 0.01
    density_sigma: 24.0
    parameter_scope: custom long-record k=20
  consensus:
    seeds: [42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56]
    cluster_count: null
    embedding_seed: 0
    embedding_neighbors: 199
    embedding_min_dist: 0.051
    maximum_modules: 5000
    minimum_mean_member_ari: 0.5
    minimum_leave_one_out_ari: 0.9
```

其中`behavior_map`必须在`pipeline.stages`中位于`behavior_consensus`之前。共识阶段复用
seed 42基线，其他成员写入`stages/behavior_consensus/members/seed_<N>/`；任务中断后会
逐成员校验输入哈希和全部输出，不重新运行完整成员。

先比较任意两次结果。ARI/NMI对簇编号置换不敏感；模块边界F1检查L2切分，行为转换边界
F1检查最终簇转换。以下命令会输出逐帧CSV、JSON和可直接查看的总览图，不达门禁返回2：

```bash
sbea-behavior-stability \
  --left-clusters /mnt/nas/rat_analyze/SBeA/outputs/custom/my_dataset/seed42/stages/behavior_map/clusters.csv \
  --right-clusters /mnt/nas/rat_analyze/SBeA/outputs/custom/my_dataset/seed43/stages/behavior_map/clusters.csv \
  --output-dir /mnt/nas/rat_analyze/SBeA/outputs/custom/my_dataset/stability_42_43 \
  --left-name seed42 --right-name seed43 \
  --boundary-tolerance-frames 3 \
  --minimum-adjusted-rand-index 0.8 \
  --minimum-module-boundary-f1 0.9 \
  --minimum-transition-boundary-f1 0.8
```

如果官方单seed结果不稳定，不能挑一张“看起来最好”的图冒充稳定结论。本工程提供独立的
共识扩展：每个成员仍完整执行官方式DTAK/UMAP/density/watershed，共识层只统计模块在
多个seed中被分到同一簇的频率，再用确定性平均链接形成最终标签；没有把DTAK替换成DTW，
共识UMAP只负责展示而不决定标签。输入必须是奇数个不同seed、相同帧数和完全相同L2边界：

```bash
sbea-behavior-consensus \
  --map-root /mnt/nas/rat_analyze/SBeA/outputs/custom/my_dataset/maps/seed42 \
  --map-root /mnt/nas/rat_analyze/SBeA/outputs/custom/my_dataset/maps/seed43 \
  --map-root /mnt/nas/rat_analyze/SBeA/outputs/custom/my_dataset/maps/seed44 \
  --map-root /mnt/nas/rat_analyze/SBeA/outputs/custom/my_dataset/maps/seed45 \
  --map-root /mnt/nas/rat_analyze/SBeA/outputs/custom/my_dataset/maps/seed46 \
  --output-dir /mnt/nas/rat_analyze/SBeA/outputs/custom/my_dataset/consensus \
  --embedding-seed 0 \
  --minimum-mean-member-ari 0.5 \
  --minimum-leave-one-out-ari 0.9
```

未显式给`--cluster-count`时，使用奇数个成员簇数的中位数。验收重点是
`behavior_consensus_summary.json`中的成员ARI、所有留一seed共识ARI、共分配置信度和输入
SHA-256，并打开`behavior_consensus_overview.png`与`behavior_consensus_graph.png`。
共识结果是官方单seed基线之后的稳定化扩展，报告中必须同时保留两者，不能反过来声称它
就是作者原始随机运行结果。

若15seed的最差留一ARI仍低于0.9，应增加行为录像长度并检查特征/切分，不再针对单个坏
seed调整簇数。不得降低`minimum_leave_one_out_ari`来把失败改成成功。公开27,000帧数据
5seed实测`0.868949`、9seed实测`0.891439`并严格返回2；15seed实测`0.958135`才通过。
900帧短窗仅`0.736410`，说明短片段尤其不适合稳定行为图谱验收。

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
  --required-stages preflight,sync_check,segmentation,pose2d,reconstruction,identity,quality_report,social_features,behavior_l1,behavior_l2_init,behavior_l2_aca,behavior_map,behavior_consensus \
  --output-json /mnt/nas/rat_analyze/SBeA/outputs/custom/my_dataset/full_v01/visual_validation.json
```

该工具不读取 stage status 代替媒体检查：它逐个限制 manifest 路径不能逃出阶段目录，
检查文件最小字节数，使用 OpenCV 打开每张图，并对每个视频真实解码首帧、中间帧和
末帧。任一媒体损坏、过小或近似纯色都会返回非零。
