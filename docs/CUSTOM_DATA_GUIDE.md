# 自定义多视角老鼠数据接入指南

> 完整的“采集 → 标注 → 四类模型训练 → 独立验证 → 批量推理 → DTAK/ACA →
> 行为聚类和图谱”操作手册见 `docs/CUSTOM_DATA_END_TO_END.md`；Python 包分层和
> 每阶段可视化契约见 `docs/PYTHON_PROJECT_ARCHITECTURE.md`。本文继续保留参数级
> 细节和已经完成的复现实测记录。

当前配置模板见 `configs/custom_dataset.example.yaml`。先复制为独立配置，不要直接改模板：

```bash
cp configs/custom_dataset.example.yaml configs/custom_dataset.yaml
python scripts/run_pipeline.py --config configs/custom_dataset.yaml --device cuda:0 --validate-only
```

## 复用已经验收的外部中间产物

当分割、姿态或重建结果已由另一项任务生成时，可以通过顶层 `inputs` 直接接入，避免复制大型 JSON、NPZ 和裁剪目录：

```yaml
inputs:
  segmentation_root: /absolute/path/to/segmentation
  pose_root: /absolute/path/to/pose2d
  reconstruction_npz: /absolute/path/to/session-reconstruction.npz
```

三项都可为 `null`；此时使用当前项目对应 stage 的输出。`pose2d` 读取 `segmentation_root`，`reconstruction` 读取 `pose_root`，`identity` 同时读取 `segmentation_root` 和 `reconstruction_npz`。路径必须是绝对路径，配置验证会检查目录/文件存在，阶段 status 也会记录实际来源。建议每种输入组合使用新的 `project.output_dir`，不要覆盖原任务。

这些路径会进入配置指纹；manifest schema v3还会对真正消费的每相机 `*-correctedresult.json`、`dlc_video_poses.npz` 和显式 `reconstruction_npz` 流式计算SHA-256。路径改变或同一路径内容改变都会在任何stage运行前返回非零，且不改写旧manifest。不会扫描原视频、未消费的raw JSON、诊断缓存或模型文件，因此正式数据和模型仍应只读、版本化保存。

旧schema v2外部输入任务不会被自动“认可当前内容”。先独立验证旧产物，再显式迁移；工具保留原manifest备份：

```bash
python scripts/migrate_manifest_input_fingerprints.py \
  --config configs/custom_dataset.yaml \
  --device cuda:0 \
  --verified
```

`--skip-input-existence-check` 只允许与 `--validate-only` 联用，用于在没有服务器数据的机器上检查YAML结构；正式运行使用该跳过参数会返回2，不能借此生成无内容指纹的manifest。

官方 rec11 的9帧实测中，重建直接读取既有 pose，身份阶段直接读取既有分割和新重建结果，均正常生成新产物。重建所有数组与原任务最大绝对差为0，身份概率、校正ID、3D和MAT/NPZ坐标最大绝对差均为0；EfficientNet实际使用 `cuda:0`，峰值显存 `493,974,016 bytes`。两阶段再次运行分别在 `0.08 s/0.07 s` 内验证产物并跳过。

长任务可使用工程内的统一启动器，它会拒绝同一日志前缀的重复活动PID，并原子保存 `.log/.pid/.status`：

```bash
nohup scripts/run_pipeline_nohup_job.sh \
  configs/custom_dataset.yaml cuda:0 \
  /mnt/nas/rat_analyze/SBeA/logs/custom_dataset \
  >/dev/null 2>&1 &
```

官方完整900帧另用 `configs/official_rec11_30s_external_full_python_robust45.yaml` 实跑10阶段：预检、同步、外部姿态重建、外部分割GPU身份、质量门禁、社会特征、L1、L2初始化、CUDA ACA和行为图谱全部在一个新输出目录完成，总用时126.14秒。schema v3覆盖四个corrected JSON和四个pose NPZ，10阶段内容校验resume为0.10秒。独立验收直接打开外部raw/corrected JSON、DLC NPZ、所有MAT/NPZ/CSV和行为图；四个3D MAT与对应NPZ最大差均为0。该配置的身份连续性参数是按3D总跳跃而非作者CSV选择的rec11工程验证值，接入自定义数据时必须用自己的人工身份片段重新确定，不能照抄。

配置语法通过后，必须先运行 `preflight`，不要直接启动模型推理。模板默认 stages 已包含该阶段：

```bash
python scripts/run_pipeline.py \
  --config configs/custom_dataset.yaml \
  --device cuda:0 \
  --stages preflight
```

`preflight` 会实际打开并解码每路视频，核对容器 FPS、总帧数、分辨率、配置帧段和同步偏移；随后按配置相机顺序加载标定，检查投影矩阵有限且秩为 3、相机中心有限且不重合。只有全部检查通过才写 `stages/preflight/preflight_summary.json` 和成功状态。`dataset.fps_tolerance` 控制容器 FPS 与配置值的允许差；需要所有视角同分辨率时设置 `dataset.require_equal_resolution: true`。这一步验证的是文件、范围和几何元数据，不会从画面内容自动估计硬件同步；触发时刻或闪光同步仍须先由采集记录确认。

官方 rec11 四路实测为 30 FPS、900 帧、1288×964，四个首帧均成功解码，MATLAB 标定按 `[3,0,1,2]` 重排后全部投影矩阵秩为 3，最近相机中心距离为 `685.5834`（标定单位）。另以错误配置注入 FPS 不一致、同步区间越界和重复标定索引，三种情况都明确非零退出且不产生成功 summary。

紧接着运行 `sync_check`。该阶段从静态机位视频提取帧间运动能量，在 `max_lag_frames` 范围内计算各视角相对参考相机的滞后相关，报告当前 offset、残余 lag、建议 offset、峰值相关和峰间距。正残余 lag 表示目标相机内容更晚，应增加该相机的 `sync_offset_frames`。模板设置 `fail_on_confident_mismatch: true`：只有相关和峰间距都超过配置阈值、且残余量超过容差时才失败；低活动或周期运动导致的模糊峰会标为 `confident: false`，不会擅自改配置。

```yaml
dataset:
  sync_diagnostics:
    reference_camera: top
    sample_frame_count: 900
    max_lag_frames: 30
    minimum_peak_correlation: 0.15
    minimum_peak_margin: 0.008
    mismatch_tolerance_frames: 1
    fail_on_confident_mismatch: true
```

官方 rec11 900 帧实测 camera-1/2 残余均为 0，camera-3 为 -1（在 1 帧容差内），跨视角峰值相关为 0.338–0.501。向 camera-1 配置人工注入 `+7` 帧后，850 帧窗口测得残余 `-7`、建议 offset 回到 0、峰值相关 0.359，严格模式按预期返回非零。此诊断是采集同步记录的补充，不替代硬件触发证据；相机移动、自动曝光突变或几乎无运动的片段应换用明确同步事件复核。

## 视频和同步

每个相机填写唯一 `name`、绝对视频路径、标定索引和相对同步偏移。每台相机的实际源起点为 `dataset.frame_start + sync_offset_frames`；正偏移表示从更晚的源帧开始取数，负偏移只有在实际起点仍非负时才允许。VisTR、DLC 和 ReID 使用同一实际起点，并在各自 summary 中记录 `source_frame_start/source_frame_stop`。所有相机必须有相同的有效时间范围；流水线不会静默补帧或复制末帧。

`dataset.fps` 是统一分析帧率。若源视频 FPS 不一致，应先保留原视频并生成带日志的同步转码副本，不能只改配置数字。`frame_start/frame_stop` 使用半开区间，便于先用 10–30 秒做最小测试。预检会同时检查每路相机的有效半开区间是否仍落在真实视频总帧数内，不会截断到短视频长度继续运行。

## 相机标定

模板采用 OpenCV YAML，顶层必须包含按标定索引排列的 `cameras` 列表；每项至少需要 `K`、`R`、`t`，可选畸变系数 `dist_coeffs`：

```yaml
cameras:
  - K: [[800, 0, 320], [0, 800, 240], [0, 0, 1]]
    R: [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    t: [0, 0, 0]
    dist_coeffs: [0.1, -0.03, 0.001, -0.002, 0.0]
  - K: [[800, 0, 320], [0, 800, 240], [0, 0, 1]]
    R: [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    t: [-100, 0, 0]
    dist_coeffs: [0.1, -0.03, 0.001, -0.002, 0.0]
```

同时支持 OpenCV FileStorage 的 `%YAML:1.0` 和 `!!opencv-matrix` 矩阵标签。`R,t` 必须表示世界坐标到相机坐标的变换，投影矩阵按 `K [R|t]` 构造。坐标单位由 `length_unit` 声明，推荐毫米。`calibration_index` 把视频相机映射到 `cameras` 条目，禁止依赖视频文件列表顺序猜测。

新数据必须先做标定板重投影检查，再做老鼠关键点三角化。若 `use_distortion: true`，2D 点在三角化前通过 OpenCV 去畸变，误差统计再投影回原始畸变像素；若任一相机缺少畸变参数，验证阶段会报错，不自动当作零畸变。合成双相机数值测试的三维误差为 `1.42e-14`，最大带畸变重投影误差为 `5.12e-13 px`。

`inference.triangulation_mode` 支持 `linear` 和 `robust_subset`。`linear` 是忠实官方基线；`robust_subset` 在已经选定的跨视角实例 mapping 内逐关键点枚举视角子集，至少保留 `triangulation_min_views`，阈值由 `robust_reprojection_threshold_px` 控制。建议新数据先用标注3D或人工复核片段扫描阈值，不能照抄rec11的45px。输出NPZ同时保存：

跨视角实例匹配由 `inference.cross_view_matching_*` 控制。`exhaustive` 保留作者语义，精确检查 `(animal_count!)^(camera_count-1)` 个组合；`beam` 在达到 `cross_view_matching_min_cameras_before_prune` 后只保留误差最小的 `beam_width` 个部分组合；`auto` 在精确候选不超过 `max_exhaustive_candidates` 时保持精确，超过后切换beam。默认至少使用3个视角才裁剪，避免仅靠两条射线过早决定身份。若相机数不多于该最小值，beam在最终视角前根本无法裁剪，配置校验会明确失败而不是伪称加速；可以人工把最小值改为2，但必须在身份标注片段上比较mapping和3D误差。

显式 `exhaustive` 超过安全上限默认失败。只有确实评估过运行量时才设置 `cross_view_matching_allow_unsafe_exhaustive: true`。summary会记录请求/实际模式、理论精确候选数、最终候选数和每帧实际评分次数，NPZ保存 `evaluated_cross_view_candidate_counts`。beam不改变选定mapping后的 `linear/robust_subset` 三角化算法。

- `linear_raw_coords3d`：未做鲁棒细化的线性坐标；
- `reprojection_errors`：全部有效相机的残差，包括被排除外点；
- `selected_reprojection_errors`：最终内点残差；
- `triangulation_valid_mask/triangulation_inlier_mask`：有效观测与实际使用观测。

rec11 900帧的45px实验中3,618/28,800个点使用子集，全部点仍存在；官方身份3D对照RMSE从14.94降到9.30。合成异常相机测试把3D误差从276.38降到0.0589，同时仍记录外点144.41px残差。自定义模板默认启用robust，但官方复现配置明确保持linear，二者不能混报。

## 动物、关键点与骨架

- `animal_count` 必须等于 `animal_ids` 长度。
- `pose.keypoints` 的顺序就是数组、MAT 和 CSV 的关键点顺序。
- `pose.skeleton` 只允许引用已声明关键点。
- 相机数、动物数、FPS 和关键点数均来自配置，不应写死在迁移模块中。

社会特征对 `animal_count >= 2` 使用确定性的无序动物对顺序：`(0,1),(0,2),...,(N-2,N-1)`。每对的 `selseg` 和 `dist_body` 特征块按该顺序拼接，`speed` 保留 `[frame,animal,keypoint]`；NPZ 写 `animal_pairs`（零基），MAT 同时写零基和一基 pair 表。两鼠时只有 `(0,1)`，与发布定义逐元素不变。多于两鼠属于 Python 工程扩展，必须重新训练/选择行为聚类参数，不能拿两鼠行为类标签直接解释。

建议首次接入只截取 300–900 帧，逐级检查实例数、低置信关键点、跨视角匹配、重投影误差和身份连续性，再启动完整批量任务。

## 独立质量门禁和可视化

模板默认核心阶段现在运行到 `quality_report`：

```text
preflight → sync_check → segmentation → pose2d → reconstruction → identity → quality_report
```

质量阶段不会只相信前序 status。它重新读取 reconstruction、pose 和 identity NPZ，核对帧数、相机数、动物数、关键点数、身份逐帧一一对应、NaN/Inf、每相机及全局重投影、mapping/身份切换、3D点跳跃和骨长，并实际生成：

- `quality_report.json`；
- `reprojection_diagnostics.png`；
- `trajectory_top_view.png`；
- `skeleton_preview.png`；
- 最差重投影帧的多相机圆点/十字叠加图。

圆点是DLC 2D测量，十字是原始世界坐标3D点重新投影到相机像素。任一配置门禁超限时，报告先以 `success=false` 原子写入并保留诊断图，然后命令返回非零；不会写成功 stage status。模板阈值如下，正式使用前应在人工检查过的 pilot clip 上收紧或放宽，而不是删除门禁：

```yaml
quality:
  fail_on_threshold: true
  max_nan_fraction: 0.0
  max_mean_reprojection_px: 50.0
  max_p95_reprojection_px: 100.0
  max_frame_mean_reprojection_px: 100.0
  max_camera_p95_reprojection_px: 150.0
  maximum_identity_switch_frames: null
  maximum_point_jump: null
  maximum_bone_length: null
  top_k_reprojection_frames: 4
```

`maximum_point_jump` 和 `maximum_bone_length` 使用标定的 `length_unit`；只有根据物种体长、FPS和人工真值确定后再填写。`maximum_identity_switch_frames` 统计的是ReID轨迹列的身份分配变化，不等同于动物发生转向。默认验证当前流水线目录；也可用绝对路径 `quality.reconstruction_npz/pose_root/identity_npz` 独立复验旧产物，不需要复制大文件。

官方完整900帧 temporal-id3d 的统一实测：形状 `(900,2,16,3)`、NaN 0、平均/P95重投影 `23.18/78.61 px`，最大帧均值 `57.91 px`，身份切换为197/330。camera-0 P95为 `274.73 px`，明显差于另外三机的 `42.42/88.70/53.25 px`；因此全局P95通过不能替代每相机门禁。3D单点最大跳跃 `275.52`、最大骨长 `270.52` 也保留在报告中供外点定位。

## 场地和 ROI

`arena.size_mm` 定义有效三维范围。食槽、水嘴等区域写入 `arena.rois`，当前模板支持 `box3d` 和 `sphere`。ROI 使用与标定相同的世界坐标和单位，不能以单个相机像素框代替三维区域。

## 模型、训练和输出

模型和缓存应放在 `/mnt/nas/rat_analyze/SBeA`。预训练模型首次接入用于推理验收；重新训练时另建数据集、实验和 checkpoint 目录，不覆盖官方权重。

统一 YAML 已支持发布流程的视觉训练前置。在配置中设置 `training.enabled: true`。重新训练 YOLACT++ 使用 `[yolact_dataset, yolact_train]`；生成伪标签和训练 VisTR 使用 `[yolact_pseudo, coca_dataset, vistr_train]`。填写 `training.source_camera/frame_start/frame_count`、人工复核标签、YOLACT 权重和 VisTR 初始/恢复权重。运行命令仍是：

```bash
python scripts/run_pipeline.py \
  --config configs/custom_dataset.yaml \
  --device cuda:0
```

这会依次生成连续 YOLACT RLE 伪标签、带真实遮挡关系的 COCA/YTVOS 数据集和 VisTR checkpoint。输出位于 `training/yolact_pseudo`、`training/coca_dataset`、`training/vistr_model`，每段可断点校验。官方 COCA 只发布 Windows `generate_virtual_VIS.pyd`；本工程按论文的连续遮挡复制粘贴算法和该二进制暴露的数据契约重建，保留这一来源差异。自动 YOLACT mask 必须在正式训练前人工抽检和修正；9 帧只用于工程烟测。

正式 COCA 必须设置 `training.coca.source_manifest`，由不同的完整录像会话预先定义
train/valid/test。同一连续视频即使抽取不重叠帧段，也不能随机分到不同split；复制或改名后的
重复视频会被SHA-256门禁拒绝。train会话可以在自己的有效区间内有放回采样不同轨迹，
valid/test只允许不重叠采样。manifest还可给出YOLACT挖掘并人工抽检后的`valid_ranges`，
含漏检、粘连或空mask的帧绝不会进入COCA片段。

每个正式来源会话默认均匀采样120帧估计一次无动物背景；不要按15--18帧短clip估计背景，
否则原鼠可能残留成无标签的第三只“幽灵前景”。配置
`training.coca.background_sample_count: 120`、`minimum_visible_mask_fraction: 0.10`和
`maximum_trajectory_attempts: 16`。训练前必须逐格查看`coca_source_backgrounds.jpg`，并确认
summary中的`background_mode=source_session_sampled_masked_median`及
`visible_to_full_ratio_min>=0.10`；结构文件可读不能替代这项视觉验收。该10%来自公开数据
只使用train面积分布的5%/10%候选选择；接入新场地后仍应只用自己的train重新做同类消融，
不能查看valid/test后反向调合成阈值。

作者公开VisTR数据的实际规模是train/valid/test `2000/20/20`个clip，长度为15--18帧，
总帧数`33051/331/336`。自定义数据不要求机械复制这个数量，但应先固定clip长度分布和
会话split，再开始训练。单视频`clip_count: 1`只保留工程烟测兼容；它会复制到三个split并在
summary中写`split_session_overlap: true`。统一配置会拒绝用单视频多clip结果做正式训练。
发布版validation loader读取`instances_val_sub.json`，生成器同时写
`instances_valid_sub.json`用于兼容官方二进制命名。

manifest最小结构如下，路径可以是绝对路径或相对manifest文件的路径：

```json
{
  "version": 1,
  "target_animal_count": 2,
  "sources": [
    {
      "name": "day01_train",
      "split": "train",
      "video": "/mnt/nas/rat_analyze/SBeA/data/my_project/day01.mp4",
      "segmentation_json": "/mnt/nas/rat_analyze/SBeA/data/my_project/day01-reviewed.json",
      "source_frame_count": 9000,
      "valid_ranges": [[0, 2400], [2700, 9000]],
      "sampling": "with_replacement",
      "clip_count": 1800,
      "clip_length_min": 15,
      "clip_length_max": 18
    },
    {
      "name": "day02_valid",
      "split": "valid",
      "video": "/mnt/nas/rat_analyze/SBeA/data/my_project/day02.mp4",
      "segmentation_json": "/mnt/nas/rat_analyze/SBeA/data/my_project/day02-reviewed.json",
      "source_frame_count": 1800,
      "sampling": "disjoint",
      "clip_stride": 18,
      "clip_count": 20,
      "clip_length_min": 15,
      "clip_length_max": 18
    },
    {
      "name": "day03_test",
      "split": "test",
      "video": "/mnt/nas/rat_analyze/SBeA/data/my_project/day03.mp4",
      "segmentation_json": "/mnt/nas/rat_analyze/SBeA/data/my_project/day03-reviewed.json",
      "source_frame_count": 1800,
      "sampling": "disjoint",
      "clip_stride": 18,
      "clip_count": 20,
      "clip_length_min": 15,
      "clip_length_max": 18
    }
  ]
}
```

`training.yolact.labels_json` 应指向人工校正的 SBeA RLE JSON；设为 null 时才会读取当前项目的 `training/yolact_pseudo/all_self_mask.json` 做 self-training。YOLACT 训练保留官方 checkpoint 的 81 类头，mouse 使用 COCO category 1/foreground channel 0，以保证初始权重和新 `model_state.pth` 都能被推理入口严格加载。训练完成后不要在同一输出目录直接改 checkpoint 继续推理；复制 YAML、设置新的 `project.output_dir`，并把需要使用的模型路径改为 `training/yolact_model/model_state.pth`。

如果人工 JSON 只包含所选片段而不是整条原视频，设置 `training.yolact.labels_mask_start_frame: 0` 和 `training.coca.mask_start_frame: 0`；如果 JSON 保留整条视频的绝对帧序列，则通常设为与 `training.frame_start` 相同。视频帧起点和 mask 索引分开配置，不能靠静默截断对齐。

统一 ReID 训练使用 `[reid_dataset, reid_manifest, reid_train]`。推荐在
`training.reid.sessions` 中把每段完整单鼠多视角录像显式指定为 `train`、`val` 或
`test`；绝不能把同一连续视频按帧比例随机拆分。每个会话的 `cameras` 键必须与
`dataset.cameras[].name` 完全一致，拼接顺序也以该列表为准。视频帧起点和mask索引分别用
`video_start_frame`、`segmentation_start_index` 表示，不能靠静默截断对齐。

`reid_dataset` 对视频和mask计算SHA-256；视频内容即使复制或改名，也不能再次出现在另一个
会话中。mask SHA用于断点契约和来源变更检测，但不同视频恰好产生相同RLE几何不会被误报为
图像泄漏。每个身份必须至少有独立train和val会话；配置了任意test会话时，test也必须覆盖
全部身份。阶段逐张验证裁剪、保存每会话样本拼图，并拒绝输出目录里的残留旧裁剪。

已有预裁剪数据仍可通过 `training.reid.source_roots` 追加，每个root需要包含
`train/<animal_id>` 和 `val/<animal_id>`；生成数据和已有root会共同进入manifest。独立test
不进入默认训练manifest。作者发布包只有每鼠四相机30秒身份视频，没有作者训练CSV所对应的
每轮72,000张train和18,016张valid图，因此用户自己的动物必须重新采集单鼠多视角录像。
建议至少先按作者已证明的量级准备每身份约4分钟train、1分钟valid，再增加独立日期/光照的
test；这不是最低样本数定律，最终仍以自己的学习曲线和留出精度为准。社交视频中的模型预测
ID不能直接当训练真值。

统一 DLC 训练使用 `[dlc_dataset, dlc_train]`。`training.dlc.pose_npz` 指向已人工审核的 pose2d NPZ；dataset stage 创建标准 DLC 工程，train stage 保留 DLC 2.2.3/ResNet-50。这里的 `max_iterations` 是本次训练的绝对目标步数，必须大于恢复 checkpoint 的步数；例如从 `snapshot-600000` 继续到1,030,000就写 `1030000`，只做一步烟测则写 `600001`，不能写“新增步数1”。模板采用作者预算证据支持的1,030,000步忠实基线，每50,000步保存快照并只用内部valid选模；若通过学习曲线预注册更小预算，必须在实验配置和报告中写明，不能训练后看test决定延长。DLC 结束时上游 FIFO 线程可能打印 `CancelledError`，只在主 API 成功且新 snapshot 完整时写成功状态。

Linux VisTR 训练入口已提供，训练前先把经过人工核验的 tracked RLE mask 与对应视频转换为发布版 YouTube-VIS 数据契约：

```bash
python scripts/build_vistr_dataset.py \
  --video /mnt/nas/rat_analyze/SBeA/data/my_session/camera_0.mp4 \
  --segmentation-json /mnt/nas/rat_analyze/SBeA/data/my_session/camera_0-correctedresult.json \
  --output-dir /mnt/nas/rat_analyze/SBeA/data/vistr/my_mice \
  --start-frame 0 \
  --frame-count 9000

python scripts/train_vistr.py \
  --dataset-root /mnt/nas/rat_analyze/SBeA/data/vistr/my_mice \
  --initial-checkpoint /mnt/nas/rat_analyze/SBeA/models/official/checkpoint0014.pth \
  --output-dir /mnt/nas/rat_analyze/SBeA/models/vistr/my_mice \
  --device cuda:0 \
  --epochs 30 \
  --batch-size 1 \
  --workers 8 \
  --learning-rate 0.0001 \
  --backbone-learning-rate 0.00001
```

恢复训练时将 `--initial-checkpoint` 换成 `--resume-checkpoint <output-dir>/checkpoint.pth`。入口严格复用发布版 VisTR 模型、transform、criterion 和训练 engine；数据转换会拒绝空 mask、尺寸不一致、实例数变化和越界帧。自动推理产生的 mask 只能作为标注起点，正式训练前必须人工校正。

统一入口会把 `dataset.animal_count` 作为 `--instances-per-frame` 传给VisTR：模型
`num_queries = num_frames × animal_count`，matcher的`num_out`同步更新。作者checkpoint是
9帧×2鼠；自定义动物数不是2时，从作者任务权重初始化只允许重置query embedding，其余
权重仍严格加载，resume则禁止改变动物数。新动物数必须完成训练并使用新checkpoint推理；
推理入口会把checkpoint实例数与配置再次核对，不能直接用作者二鼠权重对三鼠视频静默输出
两条mask。真实完整模型三鼠构建审计已验证27 queries、matcher=3且757个共享张量加载。

Linux DeepLabCut 训练同样保留官方 ResNet-50/DLC 2.2.3。先由现有 `pose2d` NPZ 和 crop box 建标准 DLC 工程；以下命令可生成初始伪标签工程，但必须在训练前用 DLC 标注工具或等价人工流程校正关键点：

```bash
python scripts/build_dlc_training_project.py \
  --video /mnt/nas/rat_analyze/SBeA/data/my_session/camera_0.mp4 \
  --pose-npz /mnt/nas/rat_analyze/SBeA/outputs/my_session/pose2d/camera-0/dlc_video_poses.npz \
  --output-dir /mnt/nas/rat_analyze/SBeA/data/dlc/my_mice \
  --project-name my_mice_pose \
  --scorer annotator \
  --crop-size 320 \
  --training-fraction 0.8 \
  --create-training-dataset

python scripts/train_dlc.py \
  --config /mnt/nas/rat_analyze/SBeA/data/dlc/my_mice/my_mice_pose-annotator-YYYY-MM-DD/config.yaml \
  --default-backbone-initialization \
  --max-iterations 1030000 \
  --display-iterations 1000 \
  --save-iterations 50000 \
  --gpu 0
```

继续训练时把 `--default-backbone-initialization` 改为 `--resume-checkpoint-prefix <train-dir>/snapshot-N`，并把 `--max-iterations` 写成绝对目标步数。不要直接调用原始 `deeplabcut.train_network` 传入完整绝对 `multi_step`：DLC 2.2 恢复后内部调度器接收相对步数，会错误重置学习率。本工程 `scripts/train_dlc.py` 会临时把计划平移（例如600k恢复变成`[[0.002,130000],[0.001,430000]]`），训练后恢复原 `pose_cfg.yaml`，并把原/相对/绝对计划写入 `sbea_dlc_training_summary.json`。恢复后必须查看第一条日志的 `lr` 是否与原绝对计划一致。只有自定义关键点顺序与作者16点模型完全一致、并且明确做迁移学习对照时，才使用 `--initial-checkpoint-prefix <author-snapshot>`。TensorFlow 2.10 需要 `LD_LIBRARY_PATH` 包含 Conda 环境的 `lib` 和 `site-packages/torch/lib`；统一流水线和DLC长训脚本会设置该路径并先确认 `GPU:0`，通用Python导入时出现的CUDA警告不能代替这项预检。训练前务必检查 bodypart 顺序与 YAML 的 `keypoints` 完全一致。

Linux ReID 数据准备和训练入口已提供。完整的两只动物、四相机、train/val会话配置见
`configs/custom_dataset.example.yaml`；单个会话结构如下，每个身份都要另外提供独立val：

```yaml
training:
  reid:
    source_roots: []
    image_size: 224
    frame_stride: 1
    maximum_frames: null
    sessions:
      - name: mouse01_day01_train
        animal_id: mouse_01
        split: train
        cameras:
          top:
            video: /mnt/nas/rat_analyze/SBeA/data/reid/mouse_01/day01_train/top.mp4
            segmentation_json: /mnt/nas/rat_analyze/SBeA/data/reid/mouse_01/day01_train/top_masks.json
            video_start_frame: 0
            segmentation_start_index: 0
          front: {video: /mnt/nas/rat_analyze/SBeA/data/reid/mouse_01/day01_train/front.mp4, segmentation_json: /mnt/nas/rat_analyze/SBeA/data/reid/mouse_01/day01_train/front_masks.json}
          left: {video: /mnt/nas/rat_analyze/SBeA/data/reid/mouse_01/day01_train/left.mp4, segmentation_json: /mnt/nas/rat_analyze/SBeA/data/reid/mouse_01/day01_train/left_masks.json}
          right: {video: /mnt/nas/rat_analyze/SBeA/data/reid/mouse_01/day01_train/right.mp4, segmentation_json: /mnt/nas/rat_analyze/SBeA/data/reid/mouse_01/day01_train/right_masks.json}
```

先构建裁剪和固定train/val manifest，再训练：

```bash
python scripts/run_pipeline.py \
  --config configs/custom_dataset.yaml \
  --device cuda:0 \
  --stages reid_dataset,reid_manifest,reid_train
```

生成结果位于 `training/reid_dataset/{train,val,test}/<animal_id>`，每个会话同时保存
`summaries/<split>/<animal_id>/<session>.json` 和
`visualizations/<split>/<animal_id>/<session>_samples.jpg`；数据集总摘要记录相机顺序、各split
会话/裁剪数及输入指纹。只有需要兼容已有预裁剪目录时，才单独生成manifest：

```bash
python scripts/build_reid_manifest.py \
  --source-root /mnt/nas/rat_analyze/SBeA/data/reid/session_01 \
  --source-root /mnt/nas/rat_analyze/SBeA/data/reid/session_02 \
  --output /mnt/nas/rat_analyze/SBeA/data/reid/manifest.csv
```

训练 EfficientNet-B4：

```bash
python scripts/train_reid.py \
  --manifest /mnt/nas/rat_analyze/SBeA/data/reid/manifest.csv \
  --output-dir /mnt/nas/rat_analyze/SBeA/models/reid/my_mice_b4 \
  --device cuda:0 \
  --epochs 60 \
  --batch-size 64 \
  --workers 8 \
  --prefetch-factor 4 \
  --checkpoint-every 5 \
  --amp --channels-last --allow-tf32 --cudnn-benchmark \
  --learning-rate 0.0001 \
  --backbone-learning-rate 0.00001 \
  --weight-decay 0.0001 \
  --label-smoothing 0.1 \
  --no-horizontal-flip \
  --imagenet-checkpoint /mnt/nas/rat_analyze/SBeA/models/backbones/efficientnet-b4-6ed6700e.pth
```

上述加速组合在RTX 4090 D、同一公开manifest和相同batch 64上实测比FP32快约1.71倍，且
峰值显存约降低46%。不要仅为“占满显存”增大batch；batch变化会改变优化语义，需要作为新候选
重新走valid选模。`checkpoint-every 5`不减少训练轮数或每轮指标，只让完整优化器断点每5轮写盘，
最终轮仍强制保存；需要每轮可恢复时设回1。AMP不用于valid选模：训练器把每轮权重复制到独立
FP32 contiguous模型后计算valid并保存best，摘要必须包含
`selection_inference_contract=fp32_contiguous_deployment_v1`。公开1,800张valid实测AMP和FP32有
213张预测不同，不能把AMP指标当正式精度。每次训练应打开`reid_training_curve.png`检查过拟合。

恢复训练时把 `--imagenet-checkpoint` 改用 `--resume-checkpoint <output-dir>/last_training_checkpoint.pt`，四种初始化来源只能选择一个。训练 checkpoint 保存模型、优化器、epoch、类别顺序、历史、完整超参数和初始权重来源；`best_model_state.pt`/`final_model_state.pt` 是可由现有 ReID 推理严格加载的纯 state-dict。训练 summary 中的 `class_names` 顺序必须原样写入自定义 YAML 的 `identity.class_names`。上述配置是当前有证据的修复基线，不保证对所有场地最优；至少再建立“冻结骨干”和“更低骨干学习率”两个独立输出目录，只能用同一valid manifest比较。

每个候选先对同一valid清单运行 `evaluate_reid_manifest.py --split val`。通用选择器只接受valid摘要、要求相同manifest和类别顺序，并输出CSV、选模图、报告和选中checkpoint路径：

```bash
sbea-reid-select \
  --candidate freeze=/mnt/nas/rat_analyze/SBeA/experiments/reid/freeze/evaluation_valid/evaluation_summary.json \
  --candidate low_backbone=/mnt/nas/rat_analyze/SBeA/experiments/reid/low_backbone/evaluation_valid/evaluation_summary.json \
  --candidate stronger_reg=/mnt/nas/rat_analyze/SBeA/experiments/reid/stronger_reg/evaluation_valid/evaluation_summary.json \
  --minimum-macro-top1 0.90 \
  --output-dir /mnt/nas/rat_analyze/SBeA/experiments/reid/selection
```

`0.90`是教程示例门槛，正式值必须在看test前按实验用途预注册。选模完成后才生成独立test
清单并对选中模型运行一次。若test原始视频没有预先放入训练YAML，先对每只动物的完整test
会话运行一次显式裁剪（四个列表的顺序必须和相机配置一致）：

```bash
python scripts/create_reid_crops.py \
  --videos /data/test/mouse_01/top.mp4 /data/test/mouse_01/front.mp4 /data/test/mouse_01/left.mp4 /data/test/mouse_01/right.mp4 \
  --segmentations /data/test/mouse_01/top_masks.json /data/test/mouse_01/front_masks.json /data/test/mouse_01/left_masks.json /data/test/mouse_01/right_masks.json \
  --output-dir /mnt/nas/rat_analyze/SBeA/data/reid/test_crops \
  --record mouse01_day03_test --animal-id mouse_01 --split test
```

对其余身份重复，且不能复用train/val来源。评价器会把split写入摘要，test摘要无法传给上面的
选择器：

```bash
python scripts/build_reid_manifest.py \
  --source-root /mnt/nas/rat_analyze/SBeA/data/reid/test_crops \
  --split test \
  --output /mnt/nas/rat_analyze/SBeA/data/reid/test_manifest.csv

CHECKPOINT="$(< /mnt/nas/rat_analyze/SBeA/experiments/reid/selection/selected_checkpoint.txt)"
python scripts/evaluate_reid_manifest.py \
  --checkpoint "$CHECKPOINT" \
  --manifest /mnt/nas/rat_analyze/SBeA/data/reid/test_manifest.csv \
  --split test \
  --split-policy "independent date and arena test; never used for selection" \
  --output-root /mnt/nas/rat_analyze/SBeA/experiments/reid/evaluation_test \
  --device cuda:0 --batch-size 64 --workers 8
```

官方 ReID 的输入契约已恢复：同一轨迹在各相机中的实例 mask 分别取严格非零边界、resize 到 224×224，按配置相机顺序横向拼接后再 resize 到 224×224，最后使用 ImageNet mean/std。相机顺序和跨视角实例 mapping 必须与产生 3D 的 pose/mask 完全同源；不能把另一轮分割 JSON 与已有 mapping 混用。`mouse_01` 等自定义 ID 不在官方 A1–A10 checkpoint 中，必须用自己的单鼠多视角身份视频重新制作训练集并训练新分类头，不能把未知 ID 强行映射到官方类别。

`identity.correction` 支持三种明确模式。`official_forward_fill` 忠实复现发布规则：每帧独立预测已经是一一对应时接受它，出现重复身份时沿用上一帧；该规则已在官方完整27,000帧、5,078个重复帧上逐元素重现 corrpredid。`per_frame_assignment` 只用于无时序先验对照，接触区会产生更多瞬时交换。自定义模板默认 `temporal_viterbi`，联合 EfficientNet 概率和相邻帧3D运动做全序列解码：

```yaml
identity:
  correction: temporal_viterbi
  temporal_motion_scale: 50.0
  temporal_motion_weight: 0.5
  temporal_switch_penalty: 1.0
  temporal_max_states: 120
```

`temporal_motion_scale` 使用标定坐标单位，应接近一帧内明显但合理的身体中心位移尺度；另外两个权重必须用带真实身份标注、包含接触/交叉的验证片段选择，不能照抄 rec11 后宣称泛化。`temporal_state_mode: auto` 在 `animal_count! <= temporal_max_states` 时保留完整exact Viterbi，超限后使用bounded beam；显式 `exact` 超限会在模型推理前失败。beam候选同时包含当前ReID匈牙利最优、上帧保留状态、依据3D连续性的运动匈牙利分配和局部身份交换，并受 `temporal_beam_width/temporal_candidate_states` 双重限制。summary记录请求/实际模式、理论排列数、每帧候选和保留状态数量。至少同时报告：身份切换帧、独立预测重复帧、选择概率、同一身份3D中心跳跃，以及人工验证集准确率。

六鼠18帧合成交叉测试的理论状态数为720，auto在exact上限120处切换beam，最多保留32/候选128个状态，恢复全部真实身份交换；显式exact按预期拒绝。rec11真实900帧保存概率上，exact、auto和显式beam三种模式的corrected IDs及assignment scores均与既有输出逐元素相同。beam是多鼠工程扩展，不应在没有人工身份真值时仅凭轨迹更平滑就宣称更准确。

`identity.coordinate_track_order` 指定每个 ReID 轨迹列对应哪条 reconstruction 坐标轨迹，必须是 `[0..animal_count-1]` 的排列。自定义数据先用默认 `[0,1,...]`；只有通过带身份标注的 3D 对照确认列反转时才修改。官方 rec11 实测为 `[1,0]`，使发布 id3d 对照 RMSE 从 188.86 降到 16.09；该记录特例已写入官方配置，不影响自定义默认值。

`behavior.social_features` 配置 back/躯干中心点、root-tail/尺度点、目标骨长、速度平滑窗和参与社会姿态的坐标。官方鼠模型使用 back 与 root_tail，且坐标选择总数必须能被 3 整除；自定义关键点拓扑需要明确修改这些名字和选择，验证器不会猜测或静默回退。该阶段已对官方 27,000 帧双方向结构逐元素验证，并在统一入口中输出 MAT/NPZ。

另用完全独立的 `3相机×3动物×5关键点×60帧×25FPS` OpenCV 标定夹具实跑预检、同步、跨视角匹配、鲁棒3D、provided identity、质量图、三鼠 pairwise 社会特征、L1、CUDA ACA-L2 和行为图。原始3D对生成真值 RMSE `3.94e-5`、平均重投影 `1.34e-6 px`、mapping错误帧0、同步残差 `[0,0,0]`；CUDA ACA合并17个L2段并生成17簇/16边短序列诊断图。该合成夹具用于证明维度和工程契约，不代表真实三鼠行为精度。

质量门禁通过后，把行为阶段追加到同一个配置：

```yaml
pipeline:
  stages:
    - preflight
    - sync_check
    - segmentation
    - pose2d
    - reconstruction
    - identity
    - quality_report
    - social_features
    - behavior_l1
    - behavior_l2_init
    - behavior_l2_aca
    - behavior_map
    - behavior_consensus
```

默认 `social_features` 读取当前项目 identity stage 的 `*-model-id3d.mat`。如果需要用新的行为参数独立复验已经验收的3D结果，可设置绝对路径 `behavior.social_features.input_id3d` 并使用新的 `project.output_dir`，无需复制大MAT文件。该路径进入manifest SHA-256：修改输入后对旧输出执行resume会在任何stage运行前拒绝，不能把另一版身份3D与旧行为图谱混用。

900帧 temporal Viterbi id3d 已从该入口真实生成13维社会特征、674个L1片段、85个连续L2模块、精确 `85×85` DTAK、8个行为簇和12条有向转换边；movement/speed/distance ACA分别在6/7/4轮收敛，segment DTAK明确使用 `cuda:0`。这个 `k=4` 只适用于30秒工程验收，不能替代下述正式长记录 `k=20`。

行为参数分为 `behavior.l1`、`behavior.l2`、`behavior.map` 和可选的
`behavior.consensus`。正式长记录推荐把共识阶段放在单seed忠实基线之后：

```yaml
pipeline:
  stages:
    - segmentation
    - pose2d
    - reconstruction
    - identity
    - social_features
    - behavior_l1
    - behavior_l2_init
    - behavior_l2_aca
    - behavior_map
    - behavior_consensus
```

`behavior.map.parameter_scope` 必须记录参数用途，例如正式长记录或 30 秒短窗适配。统一入口逐阶段校验 summary 和非空产物；ACA 出现空类、实际类数不足、目标非有限或覆盖错误时返回 2。是否在官方迭代上限内达到固定点单独记录为 `all_converged`；发布版达到上限后会返回最后一次有效结果，需要严格固定点时使用 `--require-convergence`。

官方行为分解的 `k=20` 针对每批 9,000 帧长记录。30 秒/900 帧测试中它会在 ACA 第一次迭代产生空类，不能靠吞错继续；本项目的短窗验收显式使用 `k=4`，三模态才全部收敛。自定义正式数据应优先保留 9,000 帧 batch 和 `k=20`，短视频仅在配置中明确降低类数，并把结果标注为短窗适配，不能与官方长窗 atlas 直接比较。

正式行为图谱还必须跨随机种子验证。`behavior.consensus.seeds`必须是至少3个互异整数且
数量为奇数，并包含`behavior.map.random_seed`；统一runner会复用基线seed，只计算其余
成员。成员各自记录社会特征/L2输入SHA-256并支持成员级断点续跑。使用
`evaluate_behavior_stability.py`比较逐帧ARI/NMI、
L2模块边界F1和最终行为转换边界F1；簇编号置换不会影响ARI。如果官方式单seed
DTAK→UMAP→density/watershed不稳定，可在保留全部单seed基线后使用
`build_behavior_consensus.py`构建奇数seed共分配共识。共识层不替换DTAK，只将多个官方式
标签做确定性平均链接，并输出留一seed共识ARI、输入哈希、总览图和转换图。完整命令和
门禁说明见`docs/CUSTOM_DATA_END_TO_END.md`第11.1节。

5个seed可用于开发烟测，但正式长记录模板使用15个固定seed。公开27,000帧实测5成员最差
留一ARI为`0.868949`、9成员为`0.891439`，都按0.9门禁返回2；保持同一官方单seed算法扩展
到15成员后为`0.958135`并通过。自定义数据仍必须独立复测；若15成员仍低于0.9，应增加
录像长度或重新检查行为特征/切分，不能继续盲加seed或降低门限后声称稳定。30秒工程片段
通常不足以通过这项统计门禁，视觉/3D验收与长记录行为稳定性应分别报告。

统一输出目录包含：

```text
manifest.json
stages/<stage>/status.json
training/yolact_pseudo/{rawresult,correctedresult,all_self_mask}.json
training/yolact_dataset/{images,annotations}
training/yolact_model/{last_training_checkpoint,model_state}.pth
training/coca_dataset/annotations/instances_{train,valid,test}_sub.json
training/vistr_model/checkpoint.pth
training/reid_dataset/{train,val,test}/<animal_id>/*.jpg
training/reid_dataset/visualizations/<split>/<animal_id>/*_samples.jpg
training/reid_manifest/manifest.csv
training/reid_model/{last_training_checkpoint,best_model_state,final_model_state}.pt
training/dlc_project/<project>/config.yaml
training/dlc_model/status.json
segmentation/*.json
pose2d/*.npz and *.csv
identity/*.csv
reconstruction/*-raw3d.mat, *-rot3d.mat, *-id3d.mat, *.npz
identity/*-id3d.mat, *-model-id3d.mat, identity_predictions.npz
stages/behavior_l1/l1_*.npz, l1_segments.csv
stages/behavior_l2_init/l2_initial_*.npz
stages/behavior_l2_aca/l2_*.npz, l2_segments.csv
stages/behavior_map/dtak_similarity.npy, clusters.csv, transition_edges.csv
stages/behavior_map/behavior_atlas.png, behavior_graph.png
stages/behavior_consensus/consensus_{coassignment,embedding}.npy
stages/behavior_consensus/consensus_labels.npz, clusters.csv, transition_edges.csv
stages/behavior_consensus/behavior_consensus_{overview,graph}.png
```

每阶段只有在输出非空、形状和数值检查通过后才写成功状态。失败保留日志和已有产物，`resume: true` 仅跳过已校验成功的阶段。

## 批量推理

每次实验/录像使用独立 YAML 和独立 `project.output_dir`。同一 GPU 推荐顺序批量，避免 VisTR、DLC 和 ReID 多进程抢显存：

```bash
python scripts/run_batch_pipeline.py \
  --config configs/session_001.yaml \
  --config configs/session_002.yaml \
  --device cuda:0 \
  --output-summary /mnt/nas/rat_analyze/SBeA/outputs/batches/batch_001.json
```

大量配置可写入文本文件（每行一个 YAML，空行和 `#` 注释会忽略），再用 `--config-list configs/batch_001.txt`。默认一个会话失败就停止并返回 2；`--continue-on-error` 只允许后续会话继续，不会把整批标为成功。汇总 JSON 每项记录 config、项目名、输出目录、日志、return code 和耗时，写入采用临时文件原子替换。长批任务仍应在 tmux 中运行，并把顶层 stdout/stderr 保存到 NAS 日志目录。

## 当前实现边界

截至 2026-07-17，官方四视角示例的 VisTR、DLC、多视角3D和官方已切分行为模块的Python DTAK/UMAP/watershed已实际运行。YOLACT++→COCA→VisTR 已用真实 rec11 帧完成 GPU 伪标签、虚拟遮挡数据生成和反向训练；VisTR、DeepLabCut与ReID也已纳入统一 YAML 并用真实小样本完成 GPU 训练和 resume。这些 smoke 验证工程契约，不代替正式泛化评估。官方27,000帧身份连续性规则已逐元素重现；900帧作者/模型的12帧差异已用概率、mask接触和3D跳跃定位，并新增配置化几何Viterbi候选，但因无外部身份真值不宣称准确率提升。rec11轨迹排列配置化后线性模型id3d对照RMSE为16.09；鲁棒子集重建进一步降到11.10；最新temporal-id3d又独立贯通13维社会特征、674个L1、85个收敛L2、精确 `85×85` DTAK、8簇和12边图谱。完整27,000帧ACA慢速/加速输出逐元素相同，加速约200.6倍。统一入口已覆盖数据预检、内容级同步诊断、视觉训练、视觉推理、线性/鲁棒3D、身份、独立质量门禁与可视化、社会特征及全部行为stage；真实用户标定/视频的数据级验收仍待输入数据，未实现部分不会写伪成功状态。
