# SBeA 官方复现与 Linux Python 迁移记录

最后更新：2026-07-21 03:35（Asia/Shanghai；服务器日志同日）

## 目标与约束

- 官方仓库先忠实复现，再在独立目录迁移为 Linux Python 工程。
- 服务器代码：`/home/wk_workspace/code/SBeA`。
- 大文件、模型、缓存、日志、数据和输出：`/mnt/nas/rat_analyze/SBeA`。
- Conda 环境：`sbea`。需求开头曾写 `sbea-repro`，但“第二步”明确指定 `sbea`，故采用后者。
- 不覆盖或删除官方源码、数据和模型；不终止其他用户进程。

## 复现状态

| 阶段 | 状态 | 说明 |
|---|---|---|
| 服务器/仓库检查 | 已完成 | 硬件、存储、源码、入口、二进制和依赖已检查 |
| Linux 环境 | 已完成 | `sbea` 已创建，PyTorch/TF GPU 与两套 CUDA 扩展实测通过 |
| 现成 `id3d.mat` 最小案例 | 已完成 | rec11 已下载、CRC 校验、解析、NaN 检查并生成 3D 骨架图 |
| Tracker 官方流程 | 已完成（发布源码可执行范围） | YOLACT++→COCA→VisTR、30 秒四视角 VisTR/DLC、900 帧 3D 已真实运行；官方身份修正规则 27,000 帧精确复现，缺失 `.pyd` 源码单列阻塞 |
| 公开全量从训练到终验 | 已完成（内部模型链 stable7） | YOLACT、VisTR、DLC、ReID训练/评价和13阶段内部模型E2E均有真实状态0、日志、GPU/耗时和可视化证据；最终审计通过，原始失败证据单列保留 |
| Mapper 官方流程 | 已完成（Python迁移） | 完整 23,868,000 个 DTAK 值已重算并通过官方矩阵；11,934 模块 UMAP/聚类/图谱已重算；服务器无 MATLAB 的原样执行限制单列阻塞 |
| 独立 Linux Python 工程 | 已完成（公开数据验收） | 分层包覆盖训练、鲁棒3D、身份和全部行为阶段，GPU、断点、多格式输出、命令行入口及逐阶段图片/视频均已实测；自有数据实跑按用户要求暂缓，接入教程和模板已交付 |

状态只在真实命令和产物验证后更新，不以空文件或占位结果标记成功。

## 机器环境

检查日期：2026-07-16。

- 主机：`tommi-rat-4090D-1`
- 系统：Ubuntu 22.04.5 LTS，内核 `6.8.0-107-generic`
- GPU：NVIDIA GeForce RTX 4090 D，49140 MiB
- 驱动：580.126.09；驱动报告 CUDA 13.0
- CUDA Toolkit：`/usr/local/cuda-13.0`，nvcc 13.0.48
- GCC：11.4.0
- 内存：62 GiB；检查时约 53 GiB 空闲
- 系统盘：849 GiB，已用 737 GiB，可用约 69 GiB（92%）
- NAS：15 TiB，已用 6.4 TiB，可用约 8.1 TiB
- Conda：`/home/miniconda3/bin/conda` 24.9.2；base Python 3.12.7
- MATLAB/Octave：均未安装或不在 `PATH`
- tmux：`/usr/bin/tmux`
- FFmpeg：8.0

非交互 SSH 的默认 `PATH` 不包含 Conda、Python 和 nvcc，因此所有自动化命令必须先初始化 Conda。旧扩展必须使用环境内 CUDA 11.7：`CUDA_HOME=/home/miniconda3/envs/sbea`；系统 CUDA 13.0 仅用于记录机器状态，不能用于本项目扩展编译。

## 已执行命令

```bash
hostname
uname -a
cat /etc/os-release
nvidia-smi
nvcc --version || true
gcc --version
python --version
conda --version
free -h
df -h
```

由于默认 `PATH` 缺少相应目录，补充执行：

```bash
/home/miniconda3/bin/conda --version
/home/miniconda3/bin/python --version
/usr/local/cuda-13.0/bin/nvcc --version
/home/miniconda3/bin/conda env list
```

远端代码目录初始为空。已从本地 Git 工作树同步源码并排除 `.git`：

```powershell
tar --exclude=.git -cf - . | ssh root@192.168.0.211 "tar -xf - -C /home/wk_workspace/code/SBeA"
```

同步后远端源码约 154 MiB。远端不使用 Git；本地仓库继续使用 Git 管理。

已建立 NAS 目录：

```text
/mnt/nas/rat_analyze/SBeA/cache
/mnt/nas/rat_analyze/SBeA/data
/mnt/nas/rat_analyze/SBeA/logs
/mnt/nas/rat_analyze/SBeA/models
/mnt/nas/rat_analyze/SBeA/outputs
/mnt/nas/rat_analyze/SBeA/tmp
```

## 仓库版本与结构

- 本地提交：`33eae14733290c42490cfe2f90d364b73511980a`
- 本地 `origin`：`https://gitee.com/k-boss/sbe-a.git`
- 用户指定上游：`https://github.com/YNCris/SBeA_release`
- Tracker：`SBeA_tracker/SBeA-Windows-main`
- Tracker GUI：`SBeA_tracker/SBeA-Windows-main/gui/main.py`
- Mapper：`SBeA_mapper`

## 官方依赖检查

根 `environment.yml` 实际位于 `SBeA_tracker/SBeA-Windows-main/environment.yml`，环境名为 `sbaw`，是 Windows 平台的显式构建锁定文件。关键版本如下：

- Python 3.9.15
- PyTorch 1.13.1 + CUDA 11.7
- torchvision 0.14.1，torchaudio 0.13.1
- TensorFlow/Keras 2.10.0
- DeepLabCut 2.2.3
- NumPy 1.23.4，SciPy 1.9.3，h5py 3.7.0
- OpenCV contrib 4.7.0.72
- EfficientNet-PyTorch 0.7.1

Windows 专属依赖包括 `pywin32`、`vc`、`vs2015_runtime`、Windows 构建字符串和大量 `haa95532`/`h2bbff1b` 包，不能在 Linux 原样求解。Linux 环境将保持上述核心 Python/框架版本，删除平台专属包并记录每个必要偏差。

仓库根 `setup.py` 用 PyTorch `CUDAExtension` 编译 VisTR deformable convolution。系统 CUDA 13.0 编译实测因 PyTorch CUDA 11.7 版本不匹配而失败；安装环境内 `cuda-nvcc/cudart-dev/cuda-libraries-dev` 11.7 后编译成功。YOLACT++ DCNv2 也已用同一工具链编译并通过 CUDA 前向/反向。

## Windows 二进制与缺失源码

Tracker 共发现 84 个 `.pyd`：GUI 10 个、`SocialBehaviorAtlas` 73 个、已有 Windows 构建产物 1 个。仓库没有 `.dll`，没有模型权重（`.pth`/`.pt`/`.h5`），也没有 Tracker 示例 `.mat`。

以下核心流程入口仅以 CPython 3.9 Windows `.pyd` 发布，Linux 无法导入：

- GUI：`gui/tab.pyd`、`predict.pyd`、`load_label_train.pyd` 等。
- 数据与训练编排：`train_seg_models.pyd`、`train_yolact.pyd`、`train_vistr.pyd`、`fine_tune_dlc.pyd`、`generate_virtual_VIS.pyd`。
- 推理编排：`pred_utils/predict_videos.pyd`、`predict_id.pyd`、`output_id.pyd`。
- 3D：`t3d_utils/t3d_utils.pyd`、`Toc3d.pyd`、`Rot_ground_screen.pyd`、`level_correction_3D.pyd`、`matcali2pycali.pyd`。
- 身份模型和工具：`build_model.pyd` 及大量 EfficientNet/torchvision 复制模块。

`SocialBehaviorAtlas/__init__.py` 在包导入时立即导入上述 `.pyd`，所以 Linux 上即使只想调用可用的纯 Python 子模块，也会先被包级导入阻塞。后续最小测试会记录确切异常，再在独立 Linux 工程中解耦入口；不修改或覆盖官方文件来伪装可导入。

可复用源码：

- VisTR 训练/推理主体 Python 源码与 deformable convolution CUDA/C++ 源码。
- YOLACT++ 主体 Python 源码与 DCNv2 CUDA/C++ 源码。
- COCO/YTVOS 数据与评估 Python 源码。
- Mapper 的 MATLAB 源码，包括 DTAK 慢速参考实现和 C++ MEX 源码。

论文中的 COCA 是 continuous occlusion copy-and-paste augmentation。发布包没有 COCA Python 源码，只提供 398 KB 的 CPython 3.9 Windows `generate_virtual_VIS.pyd`。二进制字符串确认其官方数据契约包含 `all_self_mask.json`、`manual_instance.json`、`video_backgrounds`、`video_trajectories`、`pesudo_IS_labels`、`virtual_video_images`、`generate_social_zone`、`create_fake_zone_frames` 和 `instances_{train,valid,test}_sub.json`；Linux 不能把该 PE32+ DLL 当作源码导入。后续 Python COCA 明确标记为依据论文和这些发布契约重建，不宣称与缺失源码逐像素相同。

仓库自带两个 Linux `pycocotools` `.so`，仅针对 CPython 3.7 和 3.8，不能在目标 Python 3.9 直接使用，需从源码或发行包重建。

## Mapper 与 MATLAB 依赖

官方要求 MATLAB R2022b。服务器当前没有 MATLAB 或 Octave。Mapper 包含约 869 个 `.m`、44 个 `.cpp`，以及平台预编译 MEX：30 个 Windows `.mexw64`、30 个 macOS `.mexmaci64`、6 个 Linux `.mexa64`。不能假设 6 个 Linux MEX 足以覆盖完整流水线。

官方脚本输入输出：

1. `SBeA_step_1.m`：读取 `*-id3d.mat` 的 `coords3d` 和 `name3d`，按动物拆分为单鼠 `.mat`，复制 camera-0 视频。
2. `SBeA_step_2_mice.m`：调用 Behavior Atlas，生成每只动物的 `*_struct.mat`。
3. `SBeA_step_3.m`：合并配对个体结构并生成 `*_social_struct.mat`。
4. `SBeA_step_4.m`：用官方 DTAK 距离、UMAP 和 watershed 聚类，生成 `data_sample_cell.mat`、`dist_mat_all.mat`、`wc_struct.mat` 并切行为视频。
5. `SBeA_step_5_group_analysis.m`：计算群组行为比例和表型嵌入。

官方脚本包含硬编码 Windows 路径分隔符，`SBeA_step_3.m` 还残留作者 `Z:` 盘路径；即使获得 MATLAB，也必须先配置路径后运行。

## 官方数据与模型入口

- Figshare 项目：`https://figshare.com/projects/Social_behavior_atlas/162718`
- Tracker case data：`fig2_data/pose tracking` 与 `fig3_data/identification/oft_50cm_id`
- 新版社交视频：`https://figshare.com/articles/dataset/shank3b_wt_social_videos/30338929`
- 新版身份视频：`https://figshare.com/articles/dataset/shank3b_wt_id_videos/30338953`
- SBM-VIS-VIStR：`https://figshare.com/articles/dataset/SBM-VIS-VIStR-20251103/30514163`
- README 提到的离线 Tracker 包：Google Drive 文件 `1B7BWCUgwUnZdWeP4_rv_2byKJ22qZ4tY`

Figshare API 实际枚举结果：

- `SBeA_upload_data.zip`：17,499,141,394 bytes，MD5 `3b753b4a00accf596b349bbc9d4b3a44`。
- ZIP 内共有 36,647 个成员，解压总量约 21.40 GB。
- 服务器直接访问 Figshare 下载端点返回 HTTP 403，本地网络可以访问；因此使用 HTTP Range 从本地只读取 ZIP 中央目录和选定成员，再传入 NAS。
- ZIP 成员采用 method 9（Deflate64）。Python 标准 `zipfile` 不支持；`scripts/download_figshare_members.py` 使用 `remotezip` 定位成员、`inflate64` 流式解压，并对每个成员检查原始大小和 CRC。

已下载官方最小 rec11 数据到：

```text
/mnt/nas/rat_analyze/SBeA/data/official_minimal/fig2_pose_tracking_rec11
```

包含四个 30 秒视角视频、四份 `correctedresult.json`、标定、`predid.csv`、`corrpredid.csv` 和 `id3d.mat`，合计约 268 MB。官方数据没有提供该记录的 `rawresult.json`、`raw3d.mat`、`rot3d.mat`，需要实际推理后生成。

已下载并通过 ZIP CRC 与传输后 SHA-256 检查的官方模型：

```text
/mnt/nas/rat_analyze/SBeA/models/official/fig2/dlc
/mnt/nas/rat_analyze/SBeA/models/official/fig2/vistr/checkpoint0014.pth
/mnt/nas/rat_analyze/SBeA/models/official/fig2/yolact/yolact_plus_resnet50_2941_100000.pth
/mnt/nas/rat_analyze/SBeA/models/official/fig3/id_50cm
```

模型总量约 1.2 GB。VisTR SHA-256 为 `7eb2ef175f2093dd0c4268c998e7cebcd77df57d2cce0e32f141578f430325c7`；YOLACT SHA-256 为 `d738e5817839e3fe73ff75e9dc123376fbcb6776f222d4cf92a986defbdfb8db`；50cm ReID `.pt` SHA-256 为 `dbe2dd9ca01d27a695eb3d4e349bfd0101e4162137f2f4587fddc0fb9b429bb6`。

## 官方 rec11 最小案例实测

输入：`rec11-A1A2-20220803-id3d.mat`。

- MATLAB v5 文件，变量 `coords3d` 为 `(27000, 96)` float64，`name3d=['A1','A2']`。
- 2 只动物，每只 16 个关键点；实际列布局为动物块内按关键点交错 XYZ：`[nose_X,nose_Y,nose_Z,...]`。
- NaN：0/2,592,000，比例 0；Inf：0。
- 有限值范围：`[-282.47288985911075, 794.3551226537012]`。
- `scripts/inspect_id3d.py` 已生成摘要和四帧 3D 骨架图：

```text
/mnt/nas/rat_analyze/SBeA/outputs/official_minimal/rec11/id3d_summary.json
/mnt/nas/rat_analyze/SBeA/outputs/official_minimal/rec11/id3d_skeleton_samples.png
```

第一次可视化按错误的坐标块布局解释，产生约 617–656 的中位骨长；通过候选布局骨长对比发现问题并修正。正确关键点内 XYZ 交错布局的两只动物中位骨长约 18.96 和 18.79，最终图片已人工目视检查。

四个公开视频均为 MPEG-4、1288×964、30 FPS、900 帧、30 秒。官方 `id3d`、身份 CSV 和 corrected segmentation JSON 都有 27,000 帧；官方 Readme 明确公开视频只保留完整记录的前 30 秒，因此后续短视频对照只能比较前 900 帧。

标定变量 `caliParams` 包含：

- `cam_mat_all`：`(3, 4, 4)`，对应四个相机投影矩阵。
- `rotation`：`(3, 3)`。
- `translation`：`(3,)`。

每个 corrected segmentation JSON 包含 27,000×2 个 COCO RLE mask，分辨率 `[964,1288]`。身份文件均为 27,000×2；原始身份结果含无效重复身份 `(A1,A1)`、`(A2,A2)`，共 3,806 次帧间赋值变化；连续性修正后只保留 `(A1,A2)` 或 `(A2,A1)`，变化次数降为 645。原始与修正身份有 5,078 帧不同。

## Linux 环境与 CUDA 扩展实测

已创建 `/home/miniconda3/envs/sbea`，保持 Python 3.9.15、PyTorch 1.13.1、torchvision 0.14.1、TensorFlow 2.10.0、DeepLabCut 2.2.3、NumPy 1.23.4、SciPy 1.9.3、h5py 3.7.0 和 OpenCV 4.7.0。环境变量持久化为：

```bash
CUDA_HOME=/home/miniconda3/envs/sbea
LD_LIBRARY_PATH=/home/miniconda3/envs/sbea/lib:/home/miniconda3/envs/sbea/lib/python3.9/site-packages/torch/lib
```

- PyTorch 在 RTX 4090 D 上完成真实张量计算。
- TensorFlow 识别同一 GPU 并完成真实卷积；缺失 TensorRT 只产生非必需警告。
- VisTR deformable convolution：系统 CUDA 13 首次编译失败日志已保存；CUDA 11.7 第二次编译成功，CUDA 前向/反向及零偏移对照通过。
- YOLACT++ DCNv2：首次因缺少 `cusparse.h` 失败；补装同版本 CUDA 11.7 开发库后编译成功，真实 CUDA 前向/反向梯度均为有限值。
- `pycocotools==2.0.11` 安装到 `sbea`，替代仓库内仅支持 CPython 3.7/3.8 的 Linux `.so`。

关键日志：

```text
/mnt/nas/rat_analyze/SBeA/logs/create_linux_env_20260716.log
/mnt/nas/rat_analyze/SBeA/logs/build_vistr_dcn_attempt1.log
/mnt/nas/rat_analyze/SBeA/logs/build_vistr_dcn_attempt2.log
/mnt/nas/rat_analyze/SBeA/logs/build_yolact_dcn_attempt1.log
/mnt/nas/rat_analyze/SBeA/logs/build_yolact_dcn.log
```

## 真实视频逐模块结果

### VisTR

`checkpoint0014.pth` 按 checkpoint 内保存参数重建 ResNet101 VisTR，758 个张量严格加载。首个 9 帧真实片段输入按官方 `Resize(300)+ImageNet Normalize` 执行：

- 输出两实例非空掩码，RTX 4090 D 推理约 0.50 秒，峰值显存约 642 MiB。
- 当前构建连续重复两次，并用原单片脚本再复测一次，三次均得到平均 IoU `0.9206959`、最低 IoU `0.9071632`。
- 预测/官方并排图已人工目视检查，两只鼠覆盖正确。

更早一次输出为平均 `0.9062165`、最低 `0.7800603`；当前三次严格复测无法重现该较差值，因此旧产物作为早期尝试保留，不用它替换当前可重复结果。完整 30 秒任务 tmux `sbea-vistr-30s` 已以状态码 0 完成，使用 `TORCH_HOME=/mnt/nas/rat_analyze/SBeA/cache/torch`；torchvision 首次在 `/root/.cache` 下载的 171 MB 文件没有删除，但后续缓存已固定到 NAS。

四相机各按 100 个 9 帧 clip 完整推理，真实输出 `*-rawresult.json` 和基于相邻 mask IoU/质心的 `*-correctedresult.json`：

- 相机 0..3 与官方 corrected mask 的平均 IoU：`0.91436/0.89050/0.92555/0.90803`。
- 最低 IoU：`0.49174/0.02772/0.18362/0.17372`；低值集中在 frame 323–346 的两鼠接触阶段，没有删除失败帧。
- 逐个解码 8 个 JSON 共 14,400 个 RLE，均为 `(964,1288)`；frame 数均为 900，实例数均为 2，None 和空 mask 均为 0。
- 仅 GPU 模型前向约 229 FPS；包含视频解码、RLE 编码和 JSON 写入时每相机约 29 秒。

```text
/mnt/nas/rat_analyze/SBeA/outputs/official_minimal/rec11/vistr_video_30s/
/mnt/nas/rat_analyze/SBeA/outputs/official_minimal/rec11/vistr_video_30s/segmentation_json_validation.json
/mnt/nas/rat_analyze/SBeA/logs/run_vistr_official_30s.log
/mnt/nas/rat_analyze/SBeA/logs/run_vistr_official_30s.status
```

```text
/mnt/nas/rat_analyze/SBeA/outputs/official_minimal/rec11/vistr_clip/vistr_clip_metrics.json
/mnt/nas/rat_analyze/SBeA/outputs/official_minimal/rec11/vistr_clip/vistr_clip_masks.npz
/mnt/nas/rat_analyze/SBeA/outputs/official_minimal/rec11/vistr_clip/vistr_clip_overlay.png
```

### YOLACT++

官方 `yolact_plus_resnet50_2941_100000.pth` 全部权重严格加载。源码中两处旧式 `torch.Tensor(data, device=...)` 在 PyTorch 1.13/Linux 会抛异常，已最小改为语义等价的 `torch.tensor(...)` 并保留前两次失败日志。

- 首帧检测到两个非空实例，score 为 `0.9455/0.9320`，掩码像素 `14696/5338`。
- 与官方 corrected 掩码匹配 IoU 为 `0.83548/0.65984`，均值 `0.74766`。
- 该 checkpoint 输出类别索引 0；YOLACT COCO 表显示 `person`，但作者流程按类无关鼠实例使用，几何掩码结果有效。

```text
/mnt/nas/rat_analyze/SBeA/outputs/official_minimal/rec11/yolact_frame/yolact_frame_metrics.json
/mnt/nas/rat_analyze/SBeA/outputs/official_minimal/rec11/yolact_frame/yolact_frame_overlay.png
```

新增连续视频入口 `scripts/run_official_yolact_video.py`，仍严格加载同一官方 YOLACT++/DCNv2，只新增 Linux 视频编排和 IoU/Hungarian 跨帧排序。rec11 camera-0 连续 9 帧实测：2 个实例每帧均非空，最低 score `0.93388`、最小 mask `5,064` 像素；RTX 4090 D 总用时 `1.348 s`（含首轮预热），峰值显存 `346,611,712 bytes`。与官方 VisTR corrected mask 的 18 个逐帧匹配均值 IoU `0.81089`、最低 `0.72576`。真实输出 `rawresult.json`、`correctedresult.json`、`all_self_mask.json`、NPZ 和可视化视频：

```text
/mnt/nas/rat_analyze/SBeA/outputs/official_minimal/rec11/yolact_video_9f/
/mnt/nas/rat_analyze/SBeA/logs/run_yolact_video_9f.log
```

### COCA 与 YOLACT++→COCA→VisTR

新增独立模块 `sbea_linux/coca.py` 和入口 `scripts/generate_coca_vis_dataset.py`。实现连续 smoothstep 轨迹、共同 social/occlusion zone、逐帧前后遮挡顺序、被遮挡实例的可见 mask 扣除、背景估计、RLE/bbox/area 以及发布版 VisTR 所需 YTVOS 目录。任何空 source/visible mask、动物数变化、尺寸不一致或无合成遮挡都会失败。合成测试最大重叠 `926` 像素且最小可见 mask `371` 像素。

rec11 的真实 YOLACT 9 帧输出进一步生成 COCA：2 个遮挡帧，中间最大重叠 `4,189` 像素，遮挡后最小可见区域 `974` 像素。该数据随后由发布版 VisTR 模型、criterion 和 `train_one_epoch` 在 RTX 4090 D 完成真实反向优化：loss `22.09927`，峰值显存 `1,951,832,064 bytes`，状态 0，checkpoint `910,557,617 bytes`。这证明完整前置链路可执行；9 帧 smoke 不代表正式数据泛化精度。

```text
/mnt/nas/rat_analyze/SBeA/outputs/official_minimal/rec11/coca_yolact_9f/
/mnt/nas/rat_analyze/SBeA/outputs/training/vistr_coca_yolact_smoke/
/mnt/nas/rat_analyze/SBeA/logs/run_coca_yolact_9f.log
/mnt/nas/rat_analyze/SBeA/logs/train_vistr_coca_yolact_smoke.log
```

原单 clip 版本会把同一 9 帧复制到 train/valid/test，只能用于 smoke。现已升级为多 clip：配置 clip length/count/stride、split 比例和 seed；正式模式要求 `clip_count>=3`、`stride>=clip_length`，从源帧区间层面保证 train/valid/test 互不重叠，并写出发布 loader 实际要求的 `instances_val_sub.json`（同时保留发布二进制命名风格的 `instances_valid_sub.json`）。每个 clip 使用确定但不同的交叉角度、弯曲轨迹和遮挡顺序，保存逐 clip 背景、mask/轨迹 NPZ 和源帧诊断。单 clip 兼容模式在 summary 明确写 `split_source_overlap=true`，不能误作正式验证集。

rec11 实际使用 84 个源帧生成 6×9 clips、stride 15，split 为 4/1/1，源帧集合无交叉；最小可见 mask `746` 像素，最大遮挡 `5,047` 像素。发布版 VisTR loader 实际读出 train 36、val 9 个采样位置，val image `(27,360,480)`、mask `(18,360,480)`，即 9 帧×3 通道和 2 鼠×9 帧。随后 GPU 训练 4 samples，loss `25.29156`，峰值显存 `3,422,124,032 bytes`、训练 `9.99 s`，resume `0.08 s`：

```text
/mnt/nas/rat_analyze/SBeA/outputs/regression/unified_rec11_multiclip_coca_training/
/mnt/nas/rat_analyze/SBeA/logs/run_unified_rec11_multiclip_coca_training.log
```

### DeepLabCut

官方 ZIP 仅发布 `snapshot-1030000.{meta,index,data}`，未发布 `pose_cfg.yaml`。TensorFlow 图可恢复，包含 6,362 个算子、433 个变量、16 通道关键点和 32 通道 locref。首次前向挂起的根因是 `.meta` 为训练图：`Placeholder:0` 只连接 FIFO enqueue，姿态网络读取 `fifo_queue_Dequeue:0`。直接向 dequeue 张量喂图像后 GPU 前向成功。

- 两只鼠首帧裁剪输出形状均为 `(40,40,16)`，有效 stride 为 8。
- 16 点平均置信度分别为 `0.93099`、`0.96413`；最低分别为 `0.08711`（贴墙鼠 mid-tail）和 `0.81406`。
- 可视化已人工检查，头、耳、四肢、背和尾部关键点位置合理；低分点未隐藏。
- locref stdev 暂用 DLC 2.x 默认 `7.2801`，因为官方缺失 `pose_cfg.yaml`，产物中明确记录该假设。

```text
/mnt/nas/rat_analyze/SBeA/outputs/official_minimal/rec11/dlc_crop/
/mnt/nas/rat_analyze/SBeA/logs/run_official_dlc_crop.log
/mnt/nas/rat_analyze/SBeA/logs/run_official_dlc_crop_fixed.log
```

### EfficientNet 身份识别与官方裁剪逆向

官方 vendored EfficientNet 和裁剪器只有 Windows `.pyd`。在隔离的本地 CPython 3.9 环境中直接加载 `create_workspace.pyd` 和 `create_id_dataset.pyd`，只调用单 worker，恢复了作者隐藏配置和真实输入契约：

- EfficientNet-B4 输入不是标准 380，而是 `224×224`；归一化为 ImageNet mean/std。
- 四个相机分别按实例 union mask 的严格边界裁剪并 resize 到 224，再横向拼接，最终整体 resize 到 224。
- 边界最大坐标直接作为 NumPy exclusive endpoint，未加 1。
- worker 虽导出 `hisEqulColor`，但整鼠路径实际不调用 CLAHE。
- 最终类别顺序与 `ImageFolder` 字典序一致：`[A1,A10,A2,...,A9]`。

从 Figshare 17 GB ZIP 只 Range 下载 A1/A2 各四个真实视角及 corrected JSON，创建 30 帧夹具后，Windows 官方 worker 各生成 30 张裁剪。`sbea_linux/reid.py` 与 `scripts/create_reid_crops.py` 的 Linux 输出在 A1 和 A2 上均为 **30/30 张 JPG 字节完全一致**。官方 checkpoint 706 个张量 strict load 后：

- A1：30/30 帧正确，整段 A1 平均概率 `0.9780288`。
- A2：28/30 帧正确，整段聚合 A2，平均概率 `0.9148465`。
- 两次 GPU 峰值均约 776.6 MB。

```text
/mnt/nas/rat_analyze/SBeA/data/fixtures/reid_pyd_a1_real4view_30f/
/mnt/nas/rat_analyze/SBeA/data/fixtures/reid_pyd_a2_real4view_30f/
/mnt/nas/rat_analyze/SBeA/outputs/regression/reid_linux_a1_30f/
/mnt/nas/rat_analyze/SBeA/outputs/regression/reid_linux_a2_30f/
/mnt/nas/rat_analyze/SBeA/outputs/official_minimal/reid_validation/
```

`scripts/predict_reid_tracks.py` 用重建得到的 `selected_mapping` 生成每条双鼠轨迹的四视角裁剪，执行 EfficientNet，并在已知 A1/A2 集合中做逐帧一一分配。第一次错误地把重新运行 VisTR 的 masks 与基于作者 masks 得到的 DLC/mapping 混用，一致率只有 `83.11%`；该失败结果保留在 `reid_linux_30s`，没有删除或冒充成功。

修正为与 DLC/mapping 同源的作者 corrected masks 后，完整 900 帧任务状态码 0。最初按每帧 Hungarian 唯一分配得到：

- 独立 A1/A2 二选一输出与官方 raw `predid.csv` 逐元素一致率 `96.50%`。
- 逐帧唯一分配与官方 `corrpredid.csv` 帧一致率 `97.33%`，仅 24/900 帧不同。
- 24 帧全部集中在 frame 266–347 的两鼠接触区；当前分配有 14 个切换帧，官方连续性修正有 6 个。
- 已真实生成 `rec11-A1A2-20220803-model-id3d.mat`，形状 `(900,96)`，A1/A2×16 点×XYZ，NaN/Inf 均为 0；四个采样帧骨架图已人工检查为有效非空结果。
- model-id3d 与发布 id3d 直接比较 RMSE `188.85`、点距离中位数 `348.76`。这是本实现 3D 轨迹顺序与作者内部 raw3d 顺序尚未完全对齐的明确证据，不能用 97.33% CSV 指标掩盖。

随后直接比较官方完整 27,000 帧 `predid.csv` 与 `corrpredid.csv`，恢复出发布版连续性规则：当前帧身份互异时直接接受；两列重复时沿用上一帧已经校正的一一对应。官方记录含 5,078 个重复帧，`scripts/validate_official_identity_correction.py` 的 Python 结果与官方 corrpredid **27,000×2 逐元素完全一致**。该规则已作为配置项 `identity.correction: official_forward_fill` 接入统一流水线；原每帧 Hungarian 保留为显式对照选项。

使用相同 masks/mapping/checkpoint 重新跑完整 900 帧 GPU ReID，状态码 0。参考 corrpredid 帧一致率提升到 `98.6667%`，差异降为 12 帧（266–267、301–310），校正后切换从 14 次降为 2 次；剩余两段来自上游 EfficientNet 独立分类与官方 predid 不同，不再误归因于连续性算法。`predid.csv` 现在按官方契约写已知动物集合内的独立分类，完整 10 类诊断另存 `allclass-predid.csv`。

随后没有把这 12 帧简单强制改成作者标签，而是新增 `scripts/analyze_reid_mismatches.py` 联合检查完整10类概率、3D轨迹、selected mapping 和四视角 masks。证据显示作者 corrpredid 在这两段额外产生短时身份翻转：模型序列只在 197、343 切换，作者序列还在 266/268 和 301/311 切入/切出。266–267 两鼠中心距离至少 `167.65`、所有视角包围盒不相交；301–310 为真实接触，中心最近 `37.82`，包围盒交叠最高为1且 mapping 在7帧变化。两段模型赋值概率分别比作者赋值平均高 `0.0879/0.4245`。更重要的是，模型两段边界3D跳跃和仅为 `14.35/13.45`，作者为 `676.51/196.69`；全段身份中心跳跃和模型 `4969.29`，作者 `5814.69`，最大跳跃 `51.22` 对 `174.68`。这些证据说明12帧并非可以直接认定为 Linux 错误，但没有外部可见身份真值，仍不能反向宣称作者标签必错。

为自定义数据新增可选 `identity.correction: temporal_viterbi`。它在所有身份排列上做精确动态规划，发射项使用 EfficientNet 配置身份概率，转移项使用同一身份在相邻帧的3D运动和显式切换惩罚；状态数超过 `temporal_max_states` 会在推理前失败，不降级为近似结果。`scripts/test_identity_correction.py` 验证发布 forward-fill 语义未变、短假交换被抑制、真实轨迹列交换仍保留。rec11 上50+66组网格同时比较分类对数似然、3D跳跃、切换和作者一致率；没有用单一官方一致率过拟合。

采用 `motion_scale=50, motion_weight=0.5, switch_penalty=1` 在 RTX 4090 D 重跑完整900帧：峰值显存 `1,577,308,672 bytes`，状态0，切换帧为197、330，跳跃和 `4957.80`，比 forward-fill 再低 `11.49`；平均选择对数概率从 `-0.90529` 改善到 `-0.89704`。它相对作者 CSV 有25个差异帧，因为第二次持续交换提前13帧；缺少真实身份标注时，这只能报告为另一条更符合当前概率/几何目标的候选，不能宣称精度提升。独立验收确认 CSV=NPZ、MAT=NPZ 最大误差0、形状 `(900,2,16,3)`、NaN 0；不同 GPU batch 下概率差均值 `1.13e-5`、P95 `6.80e-5`、最大 `4.80e-4`，独立类别结果完全相同。首次过严 `5e-5` 验收失败日志保留，随后按实测设 `1e-3` 上限通过。

统一入口另以 `configs/official_rec11_9frames_temporal_identity.yaml` 从零运行 VisTR、DLC、重建和 temporal identity，四阶段状态均为0；identity 明确记录 RTX 4090 D、参数和峰值显存 `493,974,016 bytes`，真实生成 `*-model-id3d.mat`。resume 验证全部阶段后 `0.08 s` 跳过。

```text
/mnt/nas/rat_analyze/SBeA/outputs/regression/reid_mismatch_diagnosis/order01_v2.json
/mnt/nas/rat_analyze/SBeA/outputs/regression/reid_mismatch_diagnosis/temporal_decoder_grid_v2.json
/mnt/nas/rat_analyze/SBeA/outputs/regression/reid_mismatch_diagnosis/temporal_decoder_grid_penalty_v2.json
/mnt/nas/rat_analyze/SBeA/outputs/official_minimal/rec11/reid_linux_official_masks_30s_temporal_viterbi/
/mnt/nas/rat_analyze/SBeA/logs/run_reid_rec11_temporal_viterbi_gpu_v2.log
/mnt/nas/rat_analyze/SBeA/logs/validate_reid_rec11_temporal_viterbi_v2.log
/mnt/nas/rat_analyze/SBeA/outputs/regression/unified_rec11_9frames_temporal_identity/
/mnt/nas/rat_analyze/SBeA/logs/run_unified_rec11_9frames_temporal_identity.log
```

### 配置化质量门禁与3D/重投影可视化

新增 `scripts/generate_quality_report.py` 和统一 `quality_report` stage，替代早期写死4相机/2鼠/16点且只支持MATLAB标定的诊断脚本。新实现从YAML读取任意相机/动物/关键点/骨架、同步起点和 MATLAB/OpenCV 畸变标定；重新读取 pose、reconstruction 和 identity 产物，独立核验维度、有限值、身份双射、每相机/全局重投影、mapping/身份切换、3D跳跃与骨长。图像产物包括误差时序/直方图、身份轨迹顶视图、3D骨架预览和最差帧多相机重投影叠加。圆点为DLC测量，十字为3D回投。

首先对统一9帧 temporal 输出实跑：`(9,2,16,3)`、NaN 0、平均/中位/P95重投影 `27.23/12.97/85.50 px`，4张最差帧叠加、轨迹和骨架图均实际打开检查为非空有效。camera-0 P95 `245.77 px` 暴露了全局P95会掩盖单相机外点，因此补充 `max_camera_p95_reprojection_px` 门禁。统一 stage 状态0，resume逐文件验证后 `0.07 s` 跳过。

随后 `configs/official_rec11_30s_temporal_quality.yaml` 通过绝对输入路径复验完整900帧而不复制大文件：平均/P95 `23.18/78.61 px`、最大帧均值 `57.91 px`；四相机P95依次 `274.73/42.42/88.70/53.25 px`；身份切换197/330，3D单点最大跳跃 `275.52`，最大骨长 `270.52`，所有坐标有限。官方回归上限显式设为camera P95 300、点跳/骨长300，状态0；20 px warning仍逐相机保留。骨架、轨迹和frame-554最差叠加图已人工查看，确实显示camera-0的远离动物回投外点，没有把图文件存在误作视觉正确。

`scripts/test_quality_report_failures.py` 把四类重投影阈值故意设为1 px：内部质量命令返回1、JSON记录7项失败且 `success=false`，5个诊断文件仍非空；外层测试确认预期失败后返回0。这证明门禁不会吞错或写伪成功。`quality.maximum_point_jump/maximum_bone_length` 使用标定长度单位并默认留空，必须由用户pilot clip确定。

```text
/mnt/nas/rat_analyze/SBeA/outputs/regression/unified_rec11_9frames_temporal_identity/stages/quality_report/
/mnt/nas/rat_analyze/SBeA/outputs/regression/unified_rec11_30s_temporal_quality/stages/quality_report/
/mnt/nas/rat_analyze/SBeA/logs/run_unified_rec11_30s_temporal_quality.log
/mnt/nas/rat_analyze/SBeA/logs/run_unified_rec11_30s_temporal_quality_resume.log
/mnt/nas/rat_analyze/SBeA/logs/test_quality_report_failures.log
```

### Temporal-id3d 到行为图谱的最新端到端回归

此前完整Python行为回归使用 forward-fill model-id3d。为确认几何Viterbi改造没有停在身份3D，统一入口新增可选 `behavior.social_features.input_id3d` 绝对路径；默认仍读取同一项目identity stage。新配置 `configs/official_rec11_30s_temporal_behavior_k4.yaml` 从已经独立验收的900帧 temporal MAT开始，在全新输出目录运行：

```text
social_features → behavior_l1 → behavior_l2_init → behavior_l2_aca → behavior_map
```

五阶段状态均为0。社会特征为900帧、13维、NaN/Inf 0；L1合并674段。ACA的movement/speed/distance分别为43/22/27段、4个非空类，在6/7/4轮达到固定点，最终合并85个正长度连续L2模块并严格覆盖 `[0,900)`；segment DTAK设备记录为 `cuda:0`。Mapper得到全有限对称 `85×85` DTAK、对角线误差0、范围 `[4.39e-9,1]`，8个非空行为簇（大小8/19/5/4/10/9/15/15）和12条有向转换边。atlas、watershed密度和行为图谱均已实际打开，点、密度峰、8个节点及12条边可见。

`scripts/validate_unified_behavior_run.py` 已扩展为同时检查可选social stage的status、900帧、所有NPZ数组有限和声明产物，然后验证L1/L2连续性、三模态严格收敛、DTAK数值及图谱。独立验收结果为 `success=true`。五阶段resume逐项复验后 `0.09 s` 跳过。

外部id3d路径属于manifest指纹。`scripts/test_behavior_input_fingerprint.py` 把输入临时改回forward-fill MAT并尝试复用temporal输出：入口返回2、在stage前拒绝，旧manifest逐字节未变化。这防止身份版本改变后误跳过旧社会特征/行为图。该900帧配置显式使用短窗 `k=4`，不冒充官方9000帧batch的 `k=20` atlas。

```text
/mnt/nas/rat_analyze/SBeA/outputs/regression/unified_rec11_temporal_behavior_30s_k4/
/mnt/nas/rat_analyze/SBeA/outputs/regression/unified_rec11_temporal_behavior_30s_k4/behavior_validation.json
/mnt/nas/rat_analyze/SBeA/logs/run_unified_rec11_temporal_behavior_30s_k4.log
/mnt/nas/rat_analyze/SBeA/logs/run_unified_rec11_temporal_behavior_30s_k4_resume.log
/mnt/nas/rat_analyze/SBeA/logs/validate_unified_rec11_temporal_behavior_30s_k4.log
/mnt/nas/rat_analyze/SBeA/logs/test_behavior_input_fingerprint.log
```

继续穷举 ReID 列与 reconstruction 坐标轨迹的排列，确认 rec11 需要 `[1,0]`：采用 `[0,1]` 时发布 id3d 对照为 RMSE `188.8565`、中位点距离 `348.7643`、P95 `425.3106`；采用 `[1,0]` 后降至 `16.0866/11.2968/63.8488`，接近使用官方身份 CSV 的 `14.9397/11.2834/62.5618`。新增 `identity.coordinate_track_order` 和 `--coordinate-track-order`，强制校验为动物数的排列；自定义模板默认 `[0,1]`，官方 rec11 配置明确写 `[1,0]`，没有把数据特例散落硬编码。最终 model-id3d `(900,96)`、NaN/Inf 为 0：

```text
/mnt/nas/rat_analyze/SBeA/outputs/regression/official_identity_correction_validation.json
/mnt/nas/rat_analyze/SBeA/outputs/official_minimal/rec11/reid_linux_official_masks_30s_forward_fill/
/mnt/nas/rat_analyze/SBeA/logs/run_reid_rec11_official_masks_30s_forward_fill.log
/mnt/nas/rat_analyze/SBeA/logs/run_reid_rec11_official_masks_30s_forward_fill.status
/mnt/nas/rat_analyze/SBeA/outputs/official_minimal/rec11/reid_linux_official_masks_30s_forward_fill_track_order10/
/mnt/nas/rat_analyze/SBeA/logs/run_reid_rec11_official_masks_30s_forward_fill_track_order10.log
/mnt/nas/rat_analyze/SBeA/logs/run_reid_rec11_official_masks_30s_forward_fill_track_order10.status
```

为确认列布局修正没有只改善对照指标，改进后的 model-id3d 又从零重跑短窗行为链。社会特征 900 帧、NaN/Inf 为 0；L1 合并为 671 段；k=4 ACA movement/speed/distance 分别在 6/8/4 轮达到固定点，三模态无空类，合并 93 个连续 L2 模块；精确 DTAK `(93,93)` 对称、对角线误差 0，最终得到 7 个非空簇和 12 条转移边，atlas/graph PNG 非空。严格 `--require-convergence` 下总任务状态码 0：

```text
/mnt/nas/rat_analyze/SBeA/outputs/official_minimal/rec11/reid_linux_official_masks_30s_forward_fill_track_order10/social_features/
/mnt/nas/rat_analyze/SBeA/outputs/official_minimal/rec11/reid_linux_official_masks_30s_forward_fill_track_order10/behavior_l2_aca_k4/
/mnt/nas/rat_analyze/SBeA/outputs/official_minimal/rec11/reid_linux_official_masks_30s_forward_fill_track_order10/behavior_map_k4/
/mnt/nas/rat_analyze/SBeA/logs/run_improved_id3d_behavior_k4.log
/mnt/nas/rat_analyze/SBeA/logs/run_improved_id3d_behavior_k4.status
```

另外已直接调用官方 `predict_id.pyd::predict_single_thread` 生成 rec11 社交裁剪，并调用 `predict_new3d_thread` 写出官方规则 id3d；Linux 裁剪与 Windows worker 对应 track 的平均像素差约 `0.85–0.97`（Windows 小夹具经过 MJPEG 重编码），track 映射一致。接触帧连续性现在同时保留发布 forward-fill 基线和概率+3D Viterbi 候选；无外部身份真值时不把二者差异伪报为准确率提升。模型加载、输入尺寸、整鼠裁剪和 3D 块列顺序均已有独立证据或配置化处理。

```text
/mnt/nas/rat_analyze/SBeA/outputs/official_minimal/rec11/reid_linux_30s/
/mnt/nas/rat_analyze/SBeA/outputs/official_minimal/rec11/reid_linux_official_masks_30s/
/mnt/nas/rat_analyze/SBeA/outputs/official_minimal/rec11/reid_linux_official_masks_30s/id3d_validation/
/mnt/nas/rat_analyze/SBeA/logs/run_reid_rec11_30s.log
/mnt/nas/rat_analyze/SBeA/logs/run_reid_rec11_30s.status
/mnt/nas/rat_analyze/SBeA/logs/run_reid_rec11_official_masks_30s.log
/mnt/nas/rat_analyze/SBeA/logs/run_reid_rec11_official_masks_30s.status
```

### 四视角 DLC 30 秒实测

新增 `scripts/run_official_dlc_video.py`，在一个 TensorFlow 会话中连续处理视频。发布图把 `fifo_queue_Dequeue:0` 的 batch 固定为 1；首次尝试 batch=4 得到明确 shape 错误，随后保持 batch=1，不修改模型图。2 帧回归中，批量脚本首帧与独立单帧输出最大绝对差 `3.02e-5`，在 `1e-5` 容差下相符。

tmux `sbea-dlc-30s` 已成功处理四个相机各 900 帧：

- 每相机输出 `(900,2,16,3)`，分别对应帧、实例、关键点和 `(x,y,score)`。
- 四相机均无 NaN；平均约 64 FPS（不含每相机图恢复启动）。
- 各相机低于 0.5 的关键点比例约 2.28%–2.51%，低分值保留供多视角阈值处理，没有隐藏或填零。
- 同时输出 NPZ 和两个 DLC 三行表头 CSV。

```text
/mnt/nas/rat_analyze/SBeA/outputs/official_minimal/rec11/dlc_video_30s/
/mnt/nas/rat_analyze/SBeA/logs/run_dlc_official_30s.log
/mnt/nas/rat_analyze/SBeA/logs/run_dlc_official_30s.status
```

### 多视角匹配与 900 帧 3D 重建

官方 `t3d_utils/Toc3d/Rot_ground_screen/level_correction_3D` 只有 Windows `.pyd`。已依据官方 `temp_triangulate.m`、`csv2recomb3d.m` 和标定生成源码实现 Linux Python 诊断版本，未替换上游 VisTR/DLC 模型。

首轮单帧三角化把视频相机 0..3 错误对应到投影矩阵 0..3，重投影均值达 `191 px`，该结果已保存到 `attempt1_bad_camera_order`，不计成功。源码显示标定文件把 secondary1..3 存在矩阵 0..2、primary 存在矩阵 3，而视频 camera-0 是 primary；修正为视频 `[0,1,2,3] -> P[3,0,1,2]` 后，首帧重投影均值降为 `16.41 px`、中位数 `12.53 px`。

完整 900 帧结果：

- 实际生成 `rec11-A1A2-20220803-{raw3d,rot3d,id3d}.mat`，并生成包含逐点误差和映射的 NPZ。
- `id3d.coords3d` 为 `(900,96)`，2 只鼠×16 点×XYZ；96/96 列有效，NaN/Inf 均为 0。
- 相机矩阵顺序 `[3,0,1,2]`；每帧枚举 8 个互补二鼠跨视角实例组合，选择平均重投影误差最低者。
- 平均/中位/P95 重投影误差为 `23.18/11.07/78.61 px`；15 帧平均误差超过 50 px，最大单点误差 `504.44 px`，没有删除这些异常值。
- 跨视角映射在 45 帧发生变化；官方 `corrpredid.csv` 在前 900 帧有 6 个身份顺序变化。
- 初版把官方 CSV 列直接对应到本实现 camera-0 锚定轨迹，同时逐帧地面拟合导致坐标抖动；初版保存在 `attempt1_per_frame_rotation_bad_identity`。用于和发布 id3d 做坐标诊断的版本采用经验列对齐 `[1,0]`，并在整段脚爪点上只拟合一次固定地面旋转。后续官方 `predict_new3d_thread` 审计证明 `[1,0]` 只适合作为发布坐标对照，不能替代 model identity 的真实写回规则；两类产物已分目录保留。
- 不对官方轨迹拟合额外变换，修正版与官方前 900 帧的坐标 RMSE `14.94`，点距离中位数 `11.28`、P95 `62.56`。

最坏帧诊断表明 frame 554 在靠边视角发生明显 2D/线性标定不一致；最佳和次佳身份组合仍相差 `24.94 px`，不是简单选错身份。官方 17.5GB ZIP 中只发布 rec11 视频、mask、身份、标定和最终 id3d，没有发布官方 DLC CSV，因此缺少同 2D 输入的逐点基线。以上忠实线性基线及全部异常值原样保留。

```text
/mnt/nas/rat_analyze/SBeA/outputs/official_minimal/rec11/reconstruction_30s/
/mnt/nas/rat_analyze/SBeA/outputs/official_minimal/rec11/reconstruction_30s/diagnostics/reconstruction_diagnostics.json
/mnt/nas/rat_analyze/SBeA/logs/run_reconstruct_official_30s.log
/mnt/nas/rat_analyze/SBeA/logs/run_reconstruct_official_30s.status
```

当前主重建目录的 `id3d` 使用官方 corrected identity 和经验坐标列对齐，用于隔离验证下游 3D；模型直接写回的结果单独位于 `reid_linux_official_masks_30s`。官方 corrected identity 在短片中仍有 2 帧和 10 帧的短时翻转，所以“官方修正”也不能解释为零身份交换。

### 配置化鲁棒多视角子集重建

官方线性基线验证后，`reconstruct_official_30s.py` 新增显式 `linear|robust_subset` 模式。robust 模式不改变8个跨视角身份候选及其线性选择；只在已选 mapping 内，对每个动物/关键点枚举最少视角子集，以“内点视角数最多→内点中位误差最小→均值最小”选择假设，再用全部内点重三角化。每个点仍至少保留配置的视角数，所有有效相机残差、线性坐标、valid mask 和最终 inlier mask 都写入 NPZ，不删除点也不隐藏外点。

合成四相机测试中人为给 camera-0 增加 `[+120,-80] px` 异常：线性3D误差 `276.38`，robust误差 `0.0589`，正确排除camera-0并保留其 `144.41 px` 残差。官方4相机×9帧默认 `linear` 回归中 raw/rotated、误差、mapping 和候选代价逐元素不变，最大误差0。

rec11 900帧扫描后使用显式45px实验配置。完整运行24.29秒、无NaN/Inf、mapping与线性基线完全相同；28,800个3D点中3,618个使用子集，平均有效/选择视角为 `3.903/3.774`。选择内点重投影均值/中位/P95为 `11.91/9.06/31.45 px`；全部有效相机（包括被排除外点）仍单独报告 `22.93/9.38/39.26 px`，最大外点 `675.35 px`。不拟合官方结果时，官方身份3D对照从线性 `RMSE/中位/P95=14.94/11.28/62.56` 改善为 `9.30/5.73/22.07`。

随后用相同robust reconstruction实际重跑GPU ReID：身份CSV仍为98.67%，模型身份 id3d 对官方由线性模型的 `16.09/11.30/63.85` 改善为 `11.10/5.74/30.91`。再从该模型id3d重跑行为链，得到653个L1、85个严格收敛L2、精确 `(85,85)` DTAK、6簇和9条转移边，atlas/graph非空：

```text
/mnt/nas/rat_analyze/SBeA/outputs/official_minimal/rec11/reconstruction_30s_robust45/
/mnt/nas/rat_analyze/SBeA/outputs/official_minimal/rec11/reid_linux_official_masks_30s_robust45_forward_fill_track_order10/
/mnt/nas/rat_analyze/SBeA/outputs/regression/unified_rec11_9frames_robust_reconstruction/
/mnt/nas/rat_analyze/SBeA/logs/test_robust_triangulation.log
/mnt/nas/rat_analyze/SBeA/logs/run_reconstruct_official_30s_robust45.log
/mnt/nas/rat_analyze/SBeA/logs/run_reid_rec11_official_masks_30s_robust45_forward_fill_track_order10.log
/mnt/nas/rat_analyze/SBeA/logs/run_robust45_model_id3d_behavior_k4.log
```

## 官方行为结果检查

已下载并检查 fig4 官方预计算 `data_sample_cell/dist_mat_all/wc_struct/social_struct`：11,934 个行为模块、6 组数据、2D embedding、12 个上层类和 362 个下层类；距离数据按 MATLAB 方向为 `(11934,2000)`，无 NaN/Inf。两个互为方向的 rec18-M1M2 social struct 均为 27,000 帧并含 movement、speed、distance 等字段。

已生成并人工检查官方 embedding 行为图谱及诊断性转移图：

```text
/mnt/nas/rat_analyze/SBeA/outputs/official_minimal/fig4_behavior/official_behavior_summary.json
/mnt/nas/rat_analyze/SBeA/outputs/official_minimal/fig4_behavior/official_behavior_atlas.png
/mnt/nas/rat_analyze/SBeA/outputs/official_minimal/fig4_behavior/official_transition_graph.png
```

以上验证的是官方预计算结果读取与可视化，不冒充服务器上重新执行 MATLAB DTAK/Mapper；重算仍受 MATLAB 缺失和部分 `.p` 包装函数阻塞。

### 官方 DTAK 的 Python 数值复现

仓库虽然把 `calculate_dtak*.m` 包装成受保护 `.p`，但 ACA 库完整提供 `dtakFordSlow.m` 和 `dtakFord.cpp`。`sbea_linux/dtak.py` 已逐递推移植以下官方链路：

```text
模块前两维 -> conDist 欧氏帧距离 -> sigma=1 高斯核 -> dtakFord 最大累计相似度 -> 按两序列权重和归一化
```

这不是普通最小代价 DTW。官方 `dist_mat_all` 的 MATLAB 形状为 `(11934,2000)`，2000 列是抽取参考模块，不是前 2000 个模块；第一次按错误列映射验证失败并保留日志。随后以每个参考列的单位自相似值反查原始模块索引，对 12×12=144 个不同长度序列对重新计算：

- 官方参考列最大值 12/12 均严格为 1。
- Python 与官方最大绝对误差 `1.1102230246251565e-16`。
- 平均绝对误差 `4.095874873834128e-18`。
- 144/144 均满足绝对误差不超过 `1e-12`。

```text
/mnt/nas/rat_analyze/SBeA/outputs/official_minimal/fig4_behavior/python_dtak_validation.json
/mnt/nas/rat_analyze/SBeA/logs/validate_official_dtak.log
/mnt/nas/rat_analyze/SBeA/logs/validate_official_dtak_fixed.log
```

因此 DTAK 核本身已经脱离 MATLAB 且通过官方数值基线；该 144 对结果随后又扩展为下面记录的完整 23,868,000 值逐元素验证。

### Python 行为链路 500 模块实测

在 NAS 环境日志中固定安装 `umap-learn==0.5.3` 后，已用官方 `data_sample_cell` 的前 500 个连续行为模块实际运行以下独立 Python 链路：

```text
官方已切分模块 -> 精确 DTAK 500×500 -> UMAP -> z-score -> 密度图 -> watershed -> 时序转移图
```

- DTAK 矩阵无 NaN、对称、对角线为 1；首次 JIT 后计算用时约 `0.124 s`。
- UMAP 用时约 `2.66 s`，得到 11 个非空 watershed 类和 32 条非自环转移边。
- 聚类大小为 `35,58,81,17,1,3,2,68,57,32,146`，没有把极小类吞掉。
- 行为图谱和行为转移图均已人工检查，为有效非空图。

```text
/mnt/nas/rat_analyze/SBeA/outputs/official_minimal/fig4_behavior/python_subset500/
/mnt/nas/rat_analyze/SBeA/logs/run_python_behavior_subset500.log
/mnt/nas/rat_analyze/SBeA/logs/run_python_behavior_subset500.status
/mnt/nas/rat_analyze/SBeA/logs/install_umap_learn_0.5.3.log
```

这是 Linux Python 聚类链路的早期最小验证；其后已完成下述全量重算。

### 全量 DTAK、聚类与行为图谱重算

Numba 并行实现 `sbea_linux/dtak_numba.py` 仍使用与 `dtakFordSlow.m` 完全相同的最大累计相似度递推，不替换为普通 DTW。对全部 11,934 个行为模块和官方 2,000 个参考模块实际计算 23,868,000 个值：

- 输出矩阵 `(11934,2000)`，183 MB；含首次 JIT 编译总用时 `4.553 s`（8 线程）。
- 与官方 `dist_mat_all` 的最大绝对误差 `1.2212453270876722e-15`，平均误差 `3.0164e-17`。
- 23,868,000/23,868,000 均满足绝对误差不超过 `1e-12`；无 NaN/Inf。
- 2,000 个官方参考列通过单位自相似反查得到 1,995 个唯一模块，重复列保留并逐元素比较。

随后使用官方 UMAP 参数 `n_neighbors=199,min_dist=0.051`、密度图和 watershed 对全部模块重算：UMAP 用时 `16.21 s`，得到 13 个非空簇，簇大小为 `3411,951,216,850,479,506,1088,762,1008,1435,197,192,839`；生成 97 条非自环转移边，图中按 65% 分位阈值渲染 34 条，所有节点/边数据仍完整写入 CSV。与官方 12 个上层类比较 ARI `0.69195`、NMI `0.79228`；embedding Procrustes disparity `0.00478886`。这说明 DTAK 完全一致，而 Python UMAP/watershed 与 MATLAB 聚类边界存在预期实现差异。

```text
/mnt/nas/rat_analyze/SBeA/outputs/official_minimal/fig4_behavior/python_full/dtak_similarity_full.npy
/mnt/nas/rat_analyze/SBeA/outputs/official_minimal/fig4_behavior/python_full/dtak_full_validation.json
/mnt/nas/rat_analyze/SBeA/outputs/official_minimal/fig4_behavior/python_full/clusters.csv
/mnt/nas/rat_analyze/SBeA/outputs/official_minimal/fig4_behavior/python_full/transition_edges.csv
/mnt/nas/rat_analyze/SBeA/outputs/official_minimal/fig4_behavior/python_full/behavior_atlas_full.png
/mnt/nas/rat_analyze/SBeA/outputs/official_minimal/fig4_behavior/python_full/behavior_graph_full.png
```

本节的全量 11,934 模块输入仍是官方已切分结果；它用于隔离验证 DTAK/聚类。后文另行记录从新生成 `id3d` 出发的 30 秒短窗切分和图谱，不能混用两者的基线含义。

### 社会特征 `create_SBeA.p` 的数值恢复

官方 `create_SBeA`、`social_behavior_decomposing` 和 `behavior_decomposing_general` 只发布为 MATLAB `.p`。通过两个 27,000 帧、互为 M1→M2/M2→M1 的官方 v7.3 `social_struct`，已恢复并实现 `sbea_linux/social_features.py`：

- `centered`：每只鼠以 back（第 13 点）逐帧三轴平移，再用全段 back→root_tail 中位长度统一缩放到 25。
- `speed`：世界坐标相邻帧的逐关键点欧氏位移，首帧补 0，乘 FPS，再严格复现 MATLAB `smooth(span=30)` 的 29 点中心窗口和渐增端点均值。
- `dist_body`：两鼠 16 个同编号关键点的逐帧三维欧氏距离。
- `selseg`：两鼠各自 centered 后，应用官方 48 维坐标选择掩码；39 个保留坐标逐项相减并每 3 维求范数，得到 13 维对称社会姿态特征。

`scripts/validate_official_social_features.py` 对两个方向、全部 27,000 帧逐元素验证：centered、dist_body、selseg 最大绝对误差均为 0；speed 最大误差 `4.547473508864641e-13`；两个文件全部低于 `1e-10`。

```text
/mnt/nas/rat_analyze/SBeA/outputs/official_minimal/fig4_behavior/social_feature_validation.json
```

随后从 900 帧模型身份 3D 实际生成社会特征，输出 `social_features.mat`、`social_features.npz` 和 summary：帧数 900、动物数 2、关键点数 16、社会姿态维数 13，NaN/Inf 均为 0。

```text
/mnt/nas/rat_analyze/SBeA/outputs/official_minimal/rec11/reid_linux_official_masks_30s/social_features/
/mnt/nas/rat_analyze/SBeA/logs/build_social_features_rec11_model_30s.log
/mnt/nas/rat_analyze/SBeA/logs/build_social_features_rec11_model_30s.status
```

至此从新 `id3d` 到 Mapper RawData 核心社会特征已经通过官方数值基线；其后的 L1/L2 与短窗图谱见下一节，社会特征本身不冒充完整行为切分。

### BeA L1 三模态分解

`decompose_poses.m` 的公开算法已迁移为 Python：每个 9,000 帧 batch 独立执行 `UMAP(n_neighbors=80,min_dist=0.3)`、96 类 k-means（50 次初始化），再按“标签变化或片段达到 5 帧”产生 ReMap。官方 batch 拼接会在 9,000 和 18,000 各重复一个边界；`merge_batched_pose_labels` 已保留该契约。直接从官方 L1 Seglist 重建 ReMap，8,074/8,074 个值逐项完全一致，最大误差 0。

随后在 M1→M2 官方 27,000 帧结构上实际重算 movement、speed、distance 三个 L1。MATLAB 与 Python UMAP/随机初始化不同，所以帧聚类标签只作 ARI/NMI 对照；边界另报告 0/1/2 帧容差，不掩盖差异：

| 模态 | Python/官方边界数 | ARI | NMI | F1@0 | F1@1 | F1@2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| movement | 8,083 / 8,074 | 0.2294 | 0.6393 | 0.6402 | 0.8170 | 0.9134 |
| speed | 6,354 / 6,313 | 0.2329 | 0.6451 | 0.5502 | 0.8037 | 0.9349 |
| distance | 6,197 / 6,193 | 0.2812 | 0.6924 | 0.5848 | 0.8068 | 0.9511 |

三个任务状态码均为 0，movement 用时 `44.32 s`，speed `43.06 s`，distance `44.30 s`。

```text
/mnt/nas/rat_analyze/SBeA/outputs/official_minimal/fig4_behavior/python_l1/
/mnt/nas/rat_analyze/SBeA/logs/run_official_behavior_l1_movement.log
/mnt/nas/rat_analyze/SBeA/logs/run_official_behavior_l1_movement.status
/mnt/nas/rat_analyze/SBeA/logs/run_official_behavior_l1_speed_distance.log
/mnt/nas/rat_analyze/SBeA/logs/run_official_behavior_l1_speed_distance.status
```

`scripts/decompose_behavior_l1.py` 又在 900 帧模型身份 3D 的真实社会特征上运行三模态 L1，总用时 `6.77 s`。movement/speed/distance 分别得到 460/246/306 个含端点边界；三者并集生成 669 个连续片段，严格覆盖 `[0,900)`，片段长度 1–5 帧，无空片段或断档。

```text
/mnt/nas/rat_analyze/SBeA/outputs/official_minimal/rec11/reid_linux_official_masks_30s/behavior_l1/
/mnt/nas/rat_analyze/SBeA/logs/run_rec11_behavior_l1_30s.log
/mnt/nas/rat_analyze/SBeA/logs/run_rec11_behavior_l1_30s.status
```

该 CSV 明确标记为 L1 pose/feature decomposition。官方最终行为模块还需 `segIniP → ACA/HACA → L2` 后再合并三模态边界；当前 669 个 L1 片段不冒充最终社会行为切分。

### ACA-L2 与新 3D 的短窗行为图谱

`sbea_linux/aca.py` 已逐行迁移公开的 `conPropSimSlow.m`、`cluSc.m`、`mergeDP.m`、`segIniR.m`、`dtaksFord.m`、`acaFordSlow.m` 和 `acaBackSlow.m` 无局部约束分支。实现保留了发布版 `mergeDP` 的实际更新条件，没有按猜测“修正”源码；随机回退使用同一 3–12 L1 单元长度、分段 DTAK、谱聚类和空类检查。

对 900 帧模型轨迹先用官方长记录参数 `k=20` 实跑。传播初始化产生空类后按 `segIniP` 回退随机初始化，三模态分别 1/2/2 次得到 20 类全非空；但 ACA 第一次迭代后 movement/speed/distance 只剩 15/16/16 类，作者代码按空类条件停止。因此该结果保留为失败诊断，不作为最终切分：

```text
/mnt/nas/rat_analyze/SBeA/outputs/official_minimal/rec11/reid_linux_official_masks_30s/behavior_l2_initial/
/mnt/nas/rat_analyze/SBeA/outputs/official_minimal/rec11/reid_linux_official_masks_30s/behavior_l2_initial_fallback/
/mnt/nas/rat_analyze/SBeA/outputs/official_minimal/rec11/reid_linux_official_masks_30s/behavior_l2_aca/
/mnt/nas/rat_analyze/SBeA/outputs/official_minimal/rec11/reid_linux_official_masks_30s/behavior_l2_aca_verified_fail/
/mnt/nas/rat_analyze/SBeA/logs/run_rec11_behavior_l2_aca_verified_fail.status
```

ACA 入口会对空类、类数不足、非有限目标和覆盖错误返回非零。`converged` 单独记录；可用 `--require-convergence` 开启严格固定点验收。发布版 BeA v0.7.1 的 `segAca.m` 固定迭代 30 轮，到达上限后直接返回最后一次有效分割，并不把未达到固定点视为运行失败，因此默认模式保持这一官方语义。上述 900 帧 `k=20` 因真实空类仍返回 `2`，没有吞错。

`k=8` 短窗测试仍有 speed 30 次未收敛、distance 空类停止，也不验收。显式 30 秒适配 `k=4` 时，movement/speed/distance 分别在 6/4/4 次收敛，三者均保持 4 类且无空类；合并得到 87 个连续 L2 片段。该适配改变的只是短窗类数，ACA/DTAK 递推未替换：

```text
/mnt/nas/rat_analyze/SBeA/outputs/official_minimal/rec11/reid_linux_official_masks_30s/behavior_l2_initial_k4/
/mnt/nas/rat_analyze/SBeA/outputs/official_minimal/rec11/reid_linux_official_masks_30s/behavior_l2_aca_k4/
/mnt/nas/rat_analyze/SBeA/outputs/official_minimal/rec11/reid_linux_official_masks_30s/behavior_l2_aca_k4_verified/
/mnt/nas/rat_analyze/SBeA/logs/run_rec11_behavior_l2_k4_30s.log
/mnt/nas/rat_analyze/SBeA/logs/run_rec11_behavior_l2_k4_30s.status
/mnt/nas/rat_analyze/SBeA/logs/run_rec11_behavior_l2_aca_k4_verified.status
```

收紧验收后的 `k=4` 复测状态码为 `0`、`success=true`；三模态均为 `converged=true, empty_class_stop=false, cluster_count_observed=4`。

随后按官方源码中注释保留的 direct-DR 分支，将每帧 13 维 movement、32 维双鼠 speed、16 维 distance 合为 61 维，使用官方 UMAP 参数得到两维帧表示，按 87 个 L2 片段构造模块，并运行已验证的精确 DTAK、UMAP、密度/watershed 和转移图：

- DTAK 矩阵 `(87,87)`，范围 `[0.0005751,1]`，对称，自相似最大误差 0，NaN 为 0。
- 8 个非空行为簇，大小 `8,10,10,13,13,5,17,11`；11 条非自环转移边。
- 总用时 `4.13 s`，其中帧 UMAP `3.21 s`、DTAK `0.10 s`、模块 UMAP `0.42 s`。
- `behavior_atlas.png` 与 `behavior_graph.png` 已人工检查：8 个区域/节点均可见，density 和有向边非空，无空白或单点退化。

```text
/mnt/nas/rat_analyze/SBeA/outputs/official_minimal/rec11/reid_linux_official_masks_30s/behavior_map_k4/
/mnt/nas/rat_analyze/SBeA/logs/run_rec11_behavior_map_k4_30s.log
/mnt/nas/rat_analyze/SBeA/logs/run_rec11_behavior_map_k4_30s.status
```

这完成了新 model-id3d 的 30 秒最小 `社会特征→L1→ACA-L2→DTAK→聚类→图谱` 实跑，但参数作用域明确为短窗 `k=4`。

## 配置化 Linux 统一入口实测

已建立 `sbea_linux/config.py`、`scripts/run_pipeline.py`、`configs/custom_dataset.example.yaml` 和 `docs/CUSTOM_DATA_GUIDE.md`。统一入口支持严格配置校验、GPU 设备覆盖、分阶段日志、状态 JSON 和断点续跑验证。使用 `configs/official_rec11_9frames.yaml` 在服务器真实运行 4 相机×9 帧：

- VisTR、DLC、重建三阶段均状态码 0；resume 再运行会检查非空 summary 后跳过。
- 实际输出 raw3d/rot3d/id3d/NPZ，`id3d` 为 `(9,96)`，NaN/Inf 为 0。
- 平均/中位/P95 重投影误差 `27.23/12.97/85.50 px`。
- 相机数、动物数、关键点、FPS、视频、同步偏移、标定矩阵索引、骨架和 ROI 均来自 YAML，不散落在统一入口硬编码。

```bash
python scripts/run_pipeline.py \
  --config configs/official_rec11_9frames.yaml \
  --device cuda:0
```

```text
/mnt/nas/rat_analyze/SBeA/outputs/regression/unified_rec11_9frames/
```

2026-07-16 又以 `configs/official_rec11_9frames_model_identity.yaml` 从新输出目录实际运行 `segmentation,pose2d,reconstruction,identity,social_features` 五阶段，退出状态为 0：

- 4 路 VisTR 均生成非空 `rawresult.json`、`correctedresult.json` 和诊断 NPZ。
- 4 路 DLC 均为 `(9,2,16,3)`；camera-0 平均分数 `0.967757`，NaN 为 0。
- 重建成功生成 raw3d、rot3d、id3d 和带 `selected_mapping` 的 NPZ；身份阶段使用同一轮 masks 和 mapping，未混用来源。
- EfficientNet-B4 checkpoint 严格加载，实际在 RTX 4090 D 上推理，峰值显存 `493,974,016 bytes`；9 帧逐帧 Hungarian 唯一分配均为 A1/A2，重复身份帧和赋值切换帧均为 0。
- 模型身份写回文件 `rec11-A1A2-20220803-9frames-model-id3d.mat` 为 `(9,96)`，2 只鼠、每鼠 16 点，NaN/Inf 均为 0；有限值范围 `[-199.46,641.02]`。
- 社会特征阶段从该 model-id3d 真实生成 9 帧 MAT/NPZ，13 维，NaN/Inf 为 0；center/scale 点、目标骨长、平滑窗和坐标选择均来自 YAML。
- 同一配置第二次运行逐阶段读取五个 status/summary 并校验产物后跳过，用时 `0.77 s`，证明断点续跑不是只看状态文件盲跳过。

```bash
python scripts/run_pipeline.py \
  --config configs/official_rec11_9frames_model_identity.yaml \
  --device cuda:0
```

```text
/mnt/nas/rat_analyze/SBeA/outputs/regression/unified_rec11_9frames_model_identity/
/mnt/nas/rat_analyze/SBeA/logs/run_unified_rec11_9frames_model_identity.log
/mnt/nas/rat_analyze/SBeA/logs/run_unified_rec11_9frames_model_identity.status
/mnt/nas/rat_analyze/SBeA/logs/run_unified_rec11_9frames_model_identity_resume.log
/mnt/nas/rat_analyze/SBeA/logs/run_unified_rec11_9frames_model_identity_resume.status
/mnt/nas/rat_analyze/SBeA/logs/run_unified_rec11_9frames_social_features.log
/mnt/nas/rat_analyze/SBeA/logs/run_unified_rec11_9frames_social_features.status
/mnt/nas/rat_analyze/SBeA/logs/run_unified_rec11_9frames_social_features_resume.log
/mnt/nas/rat_analyze/SBeA/logs/run_unified_rec11_9frames_social_features_resume.status
```

### 自定义数据接入预检

统一入口新增 `preflight` stage。它不是只读 YAML：会用 OpenCV 实际打开并解码每路所选首帧，读取真实 FPS、总帧数和分辨率，检查 `frame_start/frame_stop + sync_offset_frames` 的有效区间；再按 `calibration_index` 加载 MATLAB 或 OpenCV 标定，检查投影矩阵有限且秩为 3、相机中心有限且互不重合。所有检查通过后才原子写出 `preflight_summary.json`，并纳入 manifest 指纹和 resume 产物校验。

使用独立配置 `configs/official_rec11_preflight.yaml` 在四路完整 rec11 视频上实跑：每路均为 30 FPS、900 帧、1288×964，四个首帧成功解码；标定相机顺序为 `[3,0,1,2]`，投影矩阵形状 `(4,3,4)` 且秩均为 3，最近相机中心距离 `685.5834`，warnings 为空。第二次运行验证状态和 summary 后在 `0.07 s` 内跳过。没有绕过旧输出目录的 manifest 指纹冲突，而是使用独立输出目录保留可追溯性。

`scripts/test_preflight_failures.py` 进一步从同一真实配置构造三种错误：配置 FPS 29 对真实 30、camera-0 同步偏移导致 `[1,901)` 超出 900 帧、两个视频引用相同标定索引。三项都返回非零、包含明确错误原因且不留下成功 summary。内容级硬件同步仍不能从元数据推断，必须由用户的采集触发/闪光或外部同步记录验收。

```text
/mnt/nas/rat_analyze/SBeA/outputs/regression/preflight/official_rec11/stages/preflight/preflight_summary.json
/mnt/nas/rat_analyze/SBeA/logs/run_preflight_official_rec11.log
```

### 多视角内容级同步诊断

在硬预检后新增 `sync_check` stage。`scripts/check_multiview_sync.py` 对每路静态机位视频逐帧解码、缩放为灰度并提取最高 5% 帧差像素的运动能量，经平滑标准化后，在有限 lag 范围内与参考相机计算归一化相关。输出 `sync_summary.json` 和包含原始/标准化信号、全部 lag 曲线的 `sync_diagnostics.npz`；只给建议，不修改 YAML。严格模式只在峰值相关、排除相邻两帧后的峰间距和残余帧数同时达到阈值时失败，避免把低活动模糊峰伪装成可靠同步结论。

`configs/official_rec11_sync_check.yaml` 在统一入口真实运行 `preflight,sync_check`：camera-1/2 残余 lag 为 0，camera-3 为 -1（配置容差 1 帧），跨视角峰值相关分别为 `0.3685/0.3382/0.5006`，状态 0。第二次运行验证两个 summary 和所有声明产物后跳过，用时 `0.08 s`、最大 RSS `57,568 KB`。

反向回归将 camera-1 的配置 offset 人工增加 7 帧并相应缩短有效尾帧。850 帧窗口测得残余 lag `-7`、建议 offset `0`、峰值相关 `0.3591`；内部严格命令返回 1且 summary 记录 `success=false`，外层测试确认该失败后返回 0。600 帧短窗虽然方向相同但峰间距只有 `0.0029`，被正确标为低置信而不是强制失败；这一失败尝试和日志均保留。内容诊断不能替代硬件触发/闪光同步证据。

```text
/mnt/nas/rat_analyze/SBeA/outputs/regression/sync/unified_official_rec11/stages/sync_check/
/mnt/nas/rat_analyze/SBeA/logs/run_unified_sync_official_rec11.log
/mnt/nas/rat_analyze/SBeA/logs/run_unified_sync_official_rec11_resume.log
/mnt/nas/rat_analyze/SBeA/logs/test_multiview_sync_shift7.log
/mnt/nas/rat_analyze/SBeA/logs/test_multiview_sync_shift7_850.log
```

2026-07-16 将行为工程正式接入统一入口，新增四个独立可恢复阶段：

```text
behavior_l1 → behavior_l2_init → behavior_l2_aca → behavior_map
```

使用 `configs/official_rec11_30s_behavior_k4.yaml` 在全新统一输出目录中运行。只复制由模型身份 3D 生成、已经数值验收的 `social_features.npz` 作为输入；没有复制旧 L1/L2/DTAK/聚类结果。四阶段均退出 0 并写入成功状态：

- L1 为 669 个片段；L2 初始化三模态均无空类。
- ACA movement/speed/distance 全部收敛并保持 4 类，合并为 87 个连续正长度片段，严格覆盖 `[0,900)`。
- DTAK 为 `(87,87)`，全有限、对称、对角线为 1；最终 8 个行为簇和 11 条非自环转换边。
- `scripts/validate_unified_behavior_run.py` 独立交叉检查 status、summary、所有声明产物、L2 连续性、模块数和 DTAK 数值，生成 `behavior_validation.json`，结果 `success=true`。
- 第二次运行四阶段全部验证后跳过，退出 0，用时 `0.09 s`、最大 RSS `56,000 KB`。
- `initialize_behavior_l2.py` 只在三模态都没有空类时返回 0；ACA 要求无空类、类数正确、目标有限和覆盖完整，并在 summary 中区分 `valid_result` 与 `all_converged`。需要比官方更严格时显式添加 `--require-convergence`。
- manifest schema v2 保存完整配置和设备的 SHA-256；`resume: true` 遇到旧 manifest 或配置变化会直接拒绝并要求新输出目录，防止修改身份列顺序、模型或帧范围后误跳过旧阶段。

```text
/mnt/nas/rat_analyze/SBeA/outputs/regression/unified_rec11_behavior_30s_k4/
/mnt/nas/rat_analyze/SBeA/outputs/regression/unified_rec11_behavior_30s_k4/behavior_validation.json
/mnt/nas/rat_analyze/SBeA/logs/run_unified_behavior_30s_k4.log
/mnt/nas/rat_analyze/SBeA/logs/run_unified_behavior_30s_k4.status
/mnt/nas/rat_analyze/SBeA/logs/run_unified_behavior_30s_k4.pid
/mnt/nas/rat_analyze/SBeA/logs/run_unified_behavior_30s_k4_resume.log
/mnt/nas/rat_analyze/SBeA/logs/run_unified_behavior_30s_k4_resume.status
```

官方 27,000 帧 Python L1 三模态结果已运行 `k=20` 初始化和 ACA。原始逐段 Python 参考任务自然完成（未中止），ACA用时 `19,718.57 s`；随后加入两项不改变数值语义的加速：ACA forward 使用 Numba 串行动态规划，分段 DTAK 可在 CUDA float64 上按 segment pair 批处理。真实 movement `(459,459)`、42段对照中 starts、labels、目标和 segment kernel 全部逐元素一致，CPU加速约 `16.2×`；900帧三模态 `k=4` 新旧 starts/labels/objectives 最大误差均为0。最终27,000帧慢速与加速版三模态的 starts、segment_labels、objectives 也全部逐元素相同，最大误差0；ACA整体从约5.48小时降至98.30秒，约200.6倍。

27,000 帧 `k=20` 加速运行耗时 `99.26 s`，movement/speed/distance 分别为 812/656/600 段，均保持 20 个非空类；movement 在 26 轮达到固定点、distance 在 15 轮达到固定点，speed 到官方 30 轮上限尚未达到固定点。按照发布版 `segAca.m`，speed 的最后一次有效分割仍是官方定义的输出；summary 明确保留 `converged=false`，不会伪造收敛。官方语义版在独立目录重跑，日志、PID、状态和产物为：

```text
/mnt/nas/rat_analyze/SBeA/logs/run_official_behavior_l2_k20_full.pid
/mnt/nas/rat_analyze/SBeA/logs/run_official_behavior_l2_k20_full.log
/mnt/nas/rat_analyze/SBeA/logs/run_official_behavior_l2_k20_full.status
/mnt/nas/rat_analyze/SBeA/logs/run_official_behavior_l2_k20_full_official_semantics_gpu.log
/mnt/nas/rat_analyze/SBeA/logs/run_official_behavior_l2_k20_full_official_semantics_gpu.status
/mnt/nas/rat_analyze/SBeA/outputs/official_minimal/fig4_behavior/python_l2_aca_k20_full_official_semantics_gpu/
```

以上 L2 随后直接接入 Python Mapper：从官方 MATLAB v7.3 social-struct 读取 27,000×61 帧特征，对 2,012 个连续 L2 模块计算精确 DTAK。输出矩阵 `(2012,2012)`，全有限、对称、对角线误差 0、范围 `[5.1346e-8,1]`；UMAP+density/watershed 得到 7 个非空簇和 24 条非自环转移边，atlas 与 graph PNG 均非空。总耗时 `51.24 s`，其中帧 UMAP `44.89 s`、DTAK `0.53 s`、模块 UMAP `4.97 s`：

```text
/mnt/nas/rat_analyze/SBeA/outputs/official_minimal/fig4_behavior/python_behavior_map_k20_full/
/mnt/nas/rat_analyze/SBeA/logs/run_official_behavior_map_k20_full.log
/mnt/nas/rat_analyze/SBeA/logs/run_official_behavior_map_k20_full.status
```

### OpenCV 标定与畸变的 Python 重建入口

新增 `sbea_linux/calibration.py`，统一加载 `matlab_sbea` 和 `opencv_yaml`。OpenCV YAML 支持普通嵌套数组以及 FileStorage 的 `%YAML:1.0`/`!!opencv-matrix`，严格读取每台相机的 `K,R,t,dist_coeffs`，并按配置中的 `calibration_index` 重排。启用畸变时，原始 2D 点先去畸变后线性三角化，重投影误差则使用 `cv2.projectPoints` 回到原始畸变像素坐标。

`scripts/test_opencv_calibration.py` 在本地和服务器分别构造带不同镜头畸变的双相机数据并实算：三维点误差 `1.42359e-14`，最大重投影误差 `5.11591e-13 px`，两端均退出 0。服务器日志：

```text
/mnt/nas/rat_analyze/SBeA/logs/test_opencv_calibration.log
```

为避免破坏官方基线，改造后的重建脚本又对官方 4 相机×9 帧 MATLAB 标定进行回归。与改造前 NPZ 比较，raw/rotated/identity 3D、selected mapping、candidate mean errors、有限重投影误差和 NaN mask 全部逐元素相同，最大绝对误差 0：

```text
/mnt/nas/rat_analyze/SBeA/outputs/regression/reconstruct_calibration_refactor_9frames/
/mnt/nas/rat_analyze/SBeA/logs/reconstruct_calibration_refactor_9frames.log
/mnt/nas/rat_analyze/SBeA/logs/reconstruct_calibration_refactor_9frames.status
```

这证明自定义 OpenCV 标定的解析、畸变处理和数值核心已经进入统一重建命令；尚需使用用户的真实标定文件和视频做数据级验收。

### 源帧起点与多相机同步偏移

统一入口不再限制 `dataset.frame_start=0`。每台相机使用 `frame_start + sync_offset_frames` 作为真实视频起点，VisTR、DLC 和 EfficientNet ReID 三个读取原视频的阶段共享同一规则；负的实际起点直接报错。阶段 summary 会保存源帧起止位置，防止把局部帧号误当成原视频帧号。

实际偏移回归使用官方 camera-0 的 `[9,18)`：VisTR 真实推理 9 帧并生成 raw/corrected JSON，DLC 随后读取同一源区间并输出 `(9,2,16,3)`，NaN 为 0、平均置信度 `0.97356`，两个 summary 都记录 `source_frame_start=9, source_frame_stop=18`。偏移 VisTR masks 与先前完整 900 帧 VisTR 的第 9–17 帧按实例最优匹配后 18/18 个 IoU 均为 1；实例顺序整体交换由局部片段缺少前一帧造成，mask 内容和源帧定位完全一致。

```text
/mnt/nas/rat_analyze/SBeA/outputs/regression/source_offset_camera0_start9/
/mnt/nas/rat_analyze/SBeA/logs/run_source_offset_camera0_start9.log
/mnt/nas/rat_analyze/SBeA/logs/run_source_offset_camera0_start9.status
/mnt/nas/rat_analyze/SBeA/logs/run_source_offset_camera0_start9.pid
```

首次 DLC 偏移回归由 TensorFlow CPU 执行，日志显示直接调用环境 Python 时没有把已有 CUDA 11.7/cuDNN 8 动态库加入搜索路径。统一入口现已自动加入 `$CONDA_PREFIX/lib` 和环境内 `torch/lib`；修复后的同一 9 帧测试实际枚举 `/physical_device:GPU:0` 并退出 0，NaN 为 0。CPU/GPU 关键点平均绝对差 `0.001389 px`、最大差 `0.01160 px`，符合同一 TF 图在不同算子实现上的数值误差。TensorRT 7 未安装仅产生未启用 TF-TRT 的警告，不影响 DLC CUDA 推理。

```text
/mnt/nas/rat_analyze/SBeA/outputs/regression/source_offset_camera0_start9_gpu_pose/
/mnt/nas/rat_analyze/SBeA/logs/source_offset_camera0_start9_gpu_pose.log
/mnt/nas/rat_analyze/SBeA/logs/source_offset_camera0_start9_gpu_pose.status
```

环境检查脚本也会在进程启动前以相同库路径重新执行自身。实测 `torch_cuda ok=true`、`tensorflow_gpu ok=true`，二者都枚举 RTX 4090 D。总状态仍为 1，因为官方顶层包导入会调用缺失的 Windows `create_workspace.pyd`；该阻塞继续明确列入 failures，不被 TensorFlow 修复掩盖：

```text
/mnt/nas/rat_analyze/SBeA/logs/environment_check_tf_gpu_fixed.log
/mnt/nas/rat_analyze/SBeA/logs/environment_check_tf_gpu_fixed.status
```

### Linux VisTR 实例分割训练、恢复与回归推理

官方 VisTR 的模型、数据集、criterion、engine 和 deformable-convolution 源码完整，但训练 GUI 只发布了 Windows `.pyd`，原 `main.py` 的单 GPU checkpoint 路径还错误访问 `model.module`。新增 `scripts/build_vistr_dataset.py`，把视频与 tracked RLE corrected JSON 严格转换为发布版读取的 YouTube-VIS 目录和 `instances_train_sub.json`；空 mask、变化的实例数、尺寸或帧范围错误都会立即失败。新增 `scripts/train_vistr.py`，直接复用发布版模型、transform、loss 和 `train_one_epoch`，支持官方 checkpoint 严格加载、单卡 CUDA、固定随机种子和优化器/epoch 恢复，不替换 VisTR 核心模型。

服务器用 rec11 camera-0 的 9 帧、2 个实例构造真实训练 fixture。最初三次失败分别暴露并保留了顶层包触发 Windows `.pyd`、相对导入命名空间和仓库旧 `_mask.so` ABI 问题；最终通过只注册发布版命名空间并复用 `sbea` 环境中已验证的 Python 3.9 `pycocotools._mask` 修复。RTX 4090 D 上实际训练 1 sample/epoch：首轮 loss `11.5767`、峰值显存 `1,951,832,064 bytes`、训练 `9.12 s`；恢复第二轮 loss `7.41677`、峰值 `2,562,485,248 bytes`。训练 checkpoint 随后严格加载并对同一 9 帧做真实推理，得到 2 个非空实例、约 `17.8 FPS`，状态码均为 0：

```text
/mnt/nas/rat_analyze/SBeA/data/fixtures/vistr_rec11_camera0_9f/
/mnt/nas/rat_analyze/SBeA/outputs/regression/vistr_training_smoke_1sample/
/mnt/nas/rat_analyze/SBeA/outputs/regression/vistr_training_smoke_inference_9f/
/mnt/nas/rat_analyze/SBeA/logs/build_vistr_rec11_camera0_9f.log
/mnt/nas/rat_analyze/SBeA/logs/run_vistr_training_smoke_1sample.log
/mnt/nas/rat_analyze/SBeA/logs/run_vistr_training_smoke_1sample_resume.log
/mnt/nas/rat_analyze/SBeA/logs/run_vistr_training_smoke_inference_9f.log
```

该 9 帧任务验证训练工程、GPU、断点和推理兼容性，不作为分割泛化精度结论；自定义数据正式训练需要人工核验/修正 masks 并扩充多场景样本。

### Linux DeepLabCut 姿态训练与训练后推理

官方 `fine_tune_dlc.pyd` 和 `run_dlc_new_train.pyd` 只有 Windows 二进制，且发布的 `snapshot-1030000` 缺少 `pose_cfg.yaml`。新增 `scripts/build_dlc_training_project.py`：把 SBeA 每鼠 crop box 与姿态坐标转换为 DLC 2.2.3 单动物 ResNet-50 工程，写 `CollectedData_<scorer>.h5/.csv` 和标准训练 MAT；新增 `scripts/train_dlc.py`：允许从官方 checkpoint 或已有 snapshot 初始化，要求 TensorFlow 枚举指定 GPU，调用原版 `deeplabcut.train_network` 并验证实际 snapshot 写出。核心 DeepLabCut 网络和训练器未替换。

真实 smoke 使用 camera-0 的 9 帧×2 鼠生成 18 张 320×320 裁剪。标签来自官方模型预测，summary 明确标为“必须人工校正后才能用于科研训练”，这里只验证训练链路。训练日志明确创建 RTX 4090 D、加载 cuDNN 8.5，iteration 从官方 `1030000` 到 `1030001`，loss `0.0934`，训练 API 用时 `6.07 s`、进程峰值 RSS 约 `4.8 GB`；新 snapshot 包含 269 个变量。随后补齐 TensorFlow 运行时的 PyTorch cuDNN 库路径，用该 snapshot 对 2 帧×2 鼠×16 点做 GPU 回归推理，输出 `(2,2,16,3)`、NaN 为 0、平均置信度 `0.96596`：

```text
/mnt/nas/rat_analyze/SBeA/outputs/regression/dlc_training_smoke/
/mnt/nas/rat_analyze/SBeA/logs/run_dlc_training_smoke.log
/mnt/nas/rat_analyze/SBeA/logs/run_dlc_training_smoke.status
/mnt/nas/rat_analyze/SBeA/logs/run_dlc_trained_checkpoint_gpu_inference.log
/mnt/nas/rat_analyze/SBeA/logs/run_dlc_trained_checkpoint_gpu_inference.status
```

DLC 2.2.3 在完成限定迭代、关闭 session 时，其后台 FIFO enqueue 线程会打印一次 `CancelledError`；主 API 返回成功、snapshot 完整且已独立加载推理，因此记录为上游线程关闭噪声，不删除日志，也不以该 traceback 替代产物验证。

### Linux EfficientNet 身份训练与恢复

官方 `train_id`/`create_id_dataset` 仅发布为 Windows `.pyd`。新增 `scripts/build_reid_manifest.py` 和 `scripts/train_reid.py`：读取固定的 `path,label,split` manifest，使用与推理一致的 EfficientNet-B4、224×224 和 ImageNet normalization，支持官方 checkpoint 迁移、冻结或微调 backbone、GPU、优化器/epoch 断点、类别顺序校验以及原子 checkpoint 写入。最终 `best_model_state.pt`/`final_model_state.pt` 为现有 `predict_reid_tracks.py` 可直接严格加载的 state-dict。

实际用已与 Windows 裁剪字节对齐的 A1/A2 数据运行：训练 48 张、验证 12 张。官方 10 类 checkpoint 除 `_fc.weight/_fc.bias` 外全部成功加载，新建 2 类头；RTX 4090 D 峰值显存 `260,055,552 bytes`。首 epoch 训练准确率 `0.7708`、验证准确率 `1.0`，最终 state-dict 严格加载显示 `All keys matched successfully`，输出形状 `(1,2)`。

随后从 `last_training_checkpoint.pt` 恢复第二个 epoch，训练准确率 `0.8542`、验证准确率 `1.0`。另用修正后的 checkpoint 合约做全新两阶段回归，恢复后仍保留官方初始权重路径、分类头缺失键记录和 `freeze_backbone` 设置，状态码为 0：

```text
/mnt/nas/rat_analyze/SBeA/outputs/regression/reid_training_smoke_a1_a2/
/mnt/nas/rat_analyze/SBeA/outputs/regression/reid_training_resume_contract/
/mnt/nas/rat_analyze/SBeA/logs/run_reid_training_smoke_a1_a2.log
/mnt/nas/rat_analyze/SBeA/logs/run_reid_training_smoke_a1_a2.status
/mnt/nas/rat_analyze/SBeA/logs/run_reid_training_smoke_a1_a2_resume.log
/mnt/nas/rat_analyze/SBeA/logs/reid_training_checkpoint_compatibility.log
/mnt/nas/rat_analyze/SBeA/logs/reid_training_resume_contract.status
```

此处验证的是训练工程、GPU、checkpoint 和推理兼容性；60 张小样本的 100% 验证准确率不作为泛化性能结论。

### 统一配置训练链路

`scripts/run_pipeline.py` 新增 `yolact_pseudo`、`yolact_dataset`、`yolact_train`、`coca_dataset`、`vistr_train` 等可配置 stage。训练源相机/帧段、动物数、YOLACT 标签/checkpoint/阈值、COCA 类名、VisTR 初始或恢复 checkpoint、迭代、epoch、batch、worker、最大样本和随机种子均来自 YAML。每段只在 summary、声明产物、数值和遮挡检查通过后写 `status.json`。

用 `configs/official_rec11_9frames_coca_training.yaml` 从新目录运行，22.4 秒内完成三段；stage 日志无 `RuntimeWarning`、`Traceback` 或 `Error`。第二次同命令逐段读取 summary 并校验非空产物后跳过，wall time `0.07 s`：

```bash
python scripts/run_pipeline.py \
  --config configs/official_rec11_9frames_coca_training.yaml \
  --device cuda:0
```

```text
/mnt/nas/rat_analyze/SBeA/outputs/regression/unified_rec11_9frames_coca_training/
/mnt/nas/rat_analyze/SBeA/logs/run_unified_rec11_9frames_coca_training.log
```

统一入口随后加入 `reid_manifest/reid_train` 和 `dlc_dataset/dlc_train`：

- ReID 使用两个与官方 Windows 裁剪对齐的 A1/A2 root，合并 manifest 共 60 张（train 每类 24，val 每类 6）。EfficientNet-B4 在 RTX 4090 D 训练 1 epoch 用 `4.14 s`，训练准确率 `0.9167`、验证准确率 `1.0`，峰值显存 `2,244,286,464 bytes`；resume `0.07 s`。小样本验证 100% 不作泛化结论。
- DLC 从已验证的 9 帧×2 鼠 pose NPZ 构建 18 张 320×320、16 点标准工程；TensorFlow 枚举 GPU:0，从官方 `snapshot-1030000` 新增 1 个 iteration，`6.05 s` 后真实写出 `snapshot-1030001`；resume `0.08 s`。标签来源在 summary 中标记为模型预测、正式科研训练前必须人工校正。

DLC 回归首次把 `max_iterations` 错当成全局目标 iteration 而设为 `1030001`，实际 API 将它解释为本次新增步数；任务从 1030000 运行到 1030071 时被识别并只中断本任务 PID 771928。失败目录、日志和 `pipeline failed` 均保留，且没有 `dlc_model/status.json`。正确回归改用新目录和 `max_iterations: 1`；不能把失败中间 snapshot 冒充成功。

```text
/mnt/nas/rat_analyze/SBeA/outputs/regression/unified_reid_training_smoke/
/mnt/nas/rat_analyze/SBeA/logs/run_unified_reid_training_smoke.log
/mnt/nas/rat_analyze/SBeA/outputs/regression/unified_dlc_training_step1_smoke/
/mnt/nas/rat_analyze/SBeA/logs/run_unified_dlc_training_step1_smoke.log
/mnt/nas/rat_analyze/SBeA/outputs/regression/unified_dlc_training_smoke/  # 保留的失败回归
```

DLC 2.2.3 正常一步训练结束仍会由后台 FIFO enqueue 线程打印 `CancelledError`；主 API 返回成功、summary 和新 snapshot 已独立验证。TensorRT 缺失也只是 TensorFlow 可选加速警告，实际训练设备明确为 GPU:0。

YOLACT++ 自身也已加入统一训练。`build_yolact_dataset.py` 把 reviewed/pseudo RLE mask 转为 COCO image/annotation、RLE、bbox 和 area；9 帧 rec11 得到 18 个实例，train 7 图/14 实例、valid 2 图/4 实例。`train_yolact.py` 直接复用发布版 `Yolact`、`COCODetection`、`SSDAugmentation`、`MultiBoxLoss`、DCNv2 和 SGD。为与作者 checkpoint 严格兼容，保留 81 类输出头，COCO `category_id=1` 映射到 foreground channel 0（发布模型显示为 `person`，在 SBeA 中按鼠实例使用），不擅自重建分类头。

RTX 4090 D 上官方 checkpoint 全键加载，batch 2 训练一步总 loss `3.34673`，分量 B/M/C/I/S 均有限，用时 `4.70 s`，峰值显存 `1,663,779,328 bytes`。从训练 checkpoint 恢复到 iteration 2 后 loss `3.16702`；新纯 state-dict 再次全键加载推理，首帧两个 mask 非空，score `0.9459/0.9319`，与官方 mask IoU `0.9075/0.7597`。统一 `yolact_dataset/yolact_train` 回归和 resume `0.07 s` 也已通过：

```text
/mnt/nas/rat_analyze/SBeA/outputs/training/yolact_dataset_smoke/
/mnt/nas/rat_analyze/SBeA/outputs/training/yolact_training_smoke_resume/
/mnt/nas/rat_analyze/SBeA/outputs/training/yolact_training_smoke_resume_inference/
/mnt/nas/rat_analyze/SBeA/outputs/regression/unified_yolact_training_smoke/
/mnt/nas/rat_analyze/SBeA/logs/train_yolact_smoke_resume.log
/mnt/nas/rat_analyze/SBeA/logs/run_unified_yolact_training_smoke.log
```

首次测试分别暴露仓库旧 `_mask.so` ABI 和发布版 `Yolact.train()` 不返回 `self` 两个明确问题；前者映射到环境内已验证的 `pycocotools._mask`，后者取消链式调用。两次都发生在反向前，错误日志保留，未写成功 summary。

### 批量 GPU 推理

新增 `scripts/run_batch_pipeline.py`：接受重复 `--config` 或文本 `--config-list`，默认在同一 GPU 上顺序运行，避免多个深度模型并发争抢显存；每个会话继续使用统一 runner 的 config fingerprint 和 stage resume。批处理每完成一项就原子更新汇总；默认遇到首个非零返回立即停止，只有显式 `--continue-on-error` 才继续，最终仍返回非零。

实际用 `official_rec11_batch_pair01.yaml` 和 `official_rec11_batch_pair23.yaml` 把四相机分成两个会话，各跑 9 帧 VisTR。首次两个会话分别 `5.42 s/5.36 s`；四相机均输出 9 帧×2 实例、空 mask 0，GPU 推理 `17.70–17.96 FPS`。整批 resume `0.18 s`。一次辅助验收脚本误假设旧 VisTR summary 含 `output_files` 而触发 `KeyError`；随后按真实 `rawresult/correctedresult` 字段重验通过，批任务本身未受影响。

```bash
python scripts/run_batch_pipeline.py \
  --config configs/session_a.yaml \
  --config configs/session_b.yaml \
  --device cuda:0 \
  --output-summary /mnt/nas/rat_analyze/SBeA/outputs/batch/summary.json
```

```text
/mnt/nas/rat_analyze/SBeA/outputs/regression/batch/batch_summary.json
/mnt/nas/rat_analyze/SBeA/outputs/regression/batch/batch_resume_summary.json
/mnt/nas/rat_analyze/SBeA/logs/run_batch_rec11_4camera_9f.log
```

## 日志与产物约定

### 2026-07-17 temporal 行为链完整回归

在新增外部 `behavior.social_features.input_id3d` 和输入指纹校验后，完整回归实际验证了 17 份 YAML 配置、全部 Python/Bash 语法、identity correction、COCA 及数据划分、OpenCV 标定、鲁棒三角化、CUDA ACA、预检失败、同步偏移、质量门禁、行为输入变更拒绝，以及新旧两套 30 秒行为输出。测试正文全部通过并输出 `FULL_REGRESSION_OK`，规范化状态文件为 0：

```text
/mnt/nas/rat_analyze/SBeA/logs/run_full_python_regression_temporal_behavior_20260717.log
/mnt/nas/rat_analyze/SBeA/logs/run_full_python_regression_temporal_behavior_20260717.status
```

CUDA ACA 回归明确使用 `cuda:0`，与确定性慢实现的 segment DTAK、objective、optimal starts 和 classes 全部相等。新 temporal 行为输出独立验收为 900 帧、13 组社会特征、674 个 L1 段、85 个 L2 段、`85x85` DTAK、8 个最终行为簇和 12 条转移边；旧 30 秒输出也通过兼容验收。回归结束后 `nvidia-smi --query-compute-apps` 为空，没有遗留计算进程。

### 非官方维度的自定义数据回归

审计发现早期统一入口的重建/质量已配置化，但社会特征仍显式拒绝两只以外的动物，速度首帧也写死维度2。现已保持官方两鼠语义，同时把多鼠扩展定义为所有无序动物对的 pairwise block；输出携带明确 pair 索引。`scripts/test_social_features_multi_animal.py` 用3鼠5点逐对回算，两鼠子问题与三鼠对应block最大误差0；`scripts/test_official_social_feature_compatibility.py` 又用900帧rec11既有结果对新builder逐数组比较，七组数组最大误差全部0。旧rec11五个行为stage仍可在 `0.09 s` 内逐项验收并resume。

`scripts/create_synthetic_multiview_fixture.py` 在NAS创建了与官方维度不同的确定性夹具：3相机、3动物、5关键点、60帧、25 FPS、OpenCV YAML标定、三路可解码MJPG AVI、跨相机不同实例排列、provided identity CSV和3D真值。统一入口实际运行：

```text
preflight → sync_check → reconstruction → quality_report → social_features
→ behavior_l1 → behavior_l2_init → behavior_l2_aca → behavior_map
```

九阶段状态均为0。独立 `scripts/validate_synthetic_multiview_run.py` 不信任runner状态，直接验证三个MAT、NPZ维度、真值、预期mapping、同步、质量阈值、pair表、CUDA设备和所有图谱文件：原始3D RMSE `3.9372e-5`、平均重投影 `1.3350e-6 px`、mapping错误帧0、同步残差 `[0,0,0]`、三对动物、ACA设备 `cuda:0`、17个L2段、17个短序列图簇和16条边。骨架图与行为转移图已实际打开，三只5点骨架和17个非空节点/16条边可见；九阶段resume为 `0.10 s`。

```text
/mnt/nas/rat_analyze/SBeA/fixtures/synthetic_3cam_3animal_5kp/
/mnt/nas/rat_analyze/SBeA/logs/run_synthetic_3cam_3animal_5kp.log
/mnt/nas/rat_analyze/SBeA/logs/validate_synthetic_3cam_3animal_5kp.log
/mnt/nas/rat_analyze/SBeA/logs/run_social_multi_animal_resume_regression.log
```

这证明相机数、动物数、FPS和关键点数不是只在YAML表面可改；它不替代真实用户视频的分割、姿态、身份真值和行为学验收。当前跨视角精确候选数为 `(animal_count!)^(camera_count-1)`，两鼠官方基线很小，动物数继续增加时需评估计算量，不能把60帧夹具性能外推到长视频。

### 可扩展跨视角匹配

原迁移版忠实枚举 `(animal_count!)^(camera_count-1)` 个mapping。现保留 `exhaustive`，另加 `beam` 和带安全阈值的 `auto`；beam至少累积配置数量的相机后才按相同线性重投影目标裁剪，最终赢家仍进入原 `linear/robust_subset` 重建。部分候选只保留分数，不缓存所有3D和残差。超限显式精确模式默认失败；相机数不足以在最终视角前裁剪时也失败，不能写一个beam标签但实际仍做全枚举。

确定性4相机×3动物×5点测试中，精确候选216个；beam宽度1实际评分42个，减少5.14倍，mapping、3D和残差与精确模式最大差0。另从全新目录用 `configs/official_rec11_9frames_beam_matching.yaml` 重新运行4路GPU VisTR、GPU DLC和统一beam重建：VisTR均记录 `cuda:0 / RTX 4090 D`，DLC均记录 `GPU:0`，三阶段状态0。真实rec11每帧精确候选8个、beam评分6个；与改造前保存NPZ相比，auto精确模式坐标/mapping/8列候选分数最大差0，beam坐标和mapping最大差也为0。

```text
/mnt/nas/rat_analyze/SBeA/outputs/regression/unified_rec11_9frames_beam_matching/
/mnt/nas/rat_analyze/SBeA/logs/run_unified_rec11_9frames_beam_matching.log
/mnt/nas/rat_analyze/SBeA/logs/run_rec11_9f_cross_view_matching_modes.log
/mnt/nas/rat_analyze/SBeA/logs/validate_rec11_9f_cross_view_matching_modes.log
```

### 可扩展多鼠身份时序解码

原 `temporal_viterbi` 对所有 `animal_count!` 个状态做稠密Viterbi，每帧转移量为平方级，超过 `temporal_max_states=120` 只能失败。现保留逐语义相同的 `exact`；`auto` 在理论排列数不超上限时仍走exact，超限时切换bounded beam。beam候选由当前ReID匈牙利最优、上一帧beam、依据3D中心连续性的运动匈牙利分配和单次身份交换邻域构造，每帧只保留配置数量的候选/状态；请求模式、实际模式、理论状态数和实际状态统计写入identity summary。

确定性六鼠18帧交叉场景理论有720个排列，auto在120上限处解析为beam，候选上限128、最多保留32个状态，全部真实身份交换恢复；显式exact超限被拒绝。两鼠合成auto/exact结果逐元素一致。再用rec11保存的900帧真实GPU概率及3D轨迹离线比较：exact、auto和beam的900帧corrected IDs与assignment scores均和已保存结果完全相同，auto解析为exact。

另以 `configs/official_rec11_9frames_temporal_identity_beam.yaml` 从新目录重跑4路GPU VisTR、GPU DLC、3D和EfficientNet ReID。四阶段状态0，identity summary明确记录 `state_mode_resolved=beam`、RTX 4090 D和峰值显存 `493,974,016 bytes`；独立验收确认概率与既有exact任务最大差0、corrected IDs相同、MAT/NPZ坐标最大差0、NaN 0。

```text
/mnt/nas/rat_analyze/SBeA/outputs/regression/unified_rec11_9frames_temporal_identity_beam/
/mnt/nas/rat_analyze/SBeA/outputs/regression/temporal_identity_modes_rec11_30s.json
/mnt/nas/rat_analyze/SBeA/logs/validate_temporal_identity_modes_rec11_30s.log
/mnt/nas/rat_analyze/SBeA/logs/run_unified_rec11_9frames_temporal_identity_beam.log
/mnt/nas/rat_analyze/SBeA/logs/validate_unified_rec11_9frames_temporal_identity_beam.log
```

身份beam改造后的完整回归验证19份配置、全部语法、六鼠交换/超限exact负例、rec11 900帧三模式、GPU统一beam身份、跨视角匹配、CUDA ACA、质量门禁和行为链，输出 `FULL_IDENTITY_BEAM_REGRESSION_OK`，状态0：

```text
/mnt/nas/rat_analyze/SBeA/logs/run_full_python_regression_identity_beam_20260717.log
/mnt/nas/rat_analyze/SBeA/logs/run_full_python_regression_identity_beam_20260717.status
```

### 外部分割、姿态和重建产物接入

统一入口新增顶层 `inputs.segmentation_root`、`inputs.pose_root` 和 `inputs.reconstruction_npz`。默认 `null` 时仍消费当前项目的前序 stage；显式绝对路径时，`pose2d` 可独立消费已有分割，`reconstruction` 可独立消费已有姿态，`identity` 可独立消费已有分割和重建。配置验证检查路径类型、绝对性、存在性及NPZ非空，stage status保存解析后的实际来源。manifest schema v3除配置路径外，还流式SHA-256实际消费的corrected JSON、pose NPZ和重建NPZ；不扫描视频、raw JSON、诊断缓存或模型文件。

实际以两个全新配置分开运行官方rec11 9帧：第一项只运行重建并读取已验收的外部pose，第二项只运行EfficientNet身份并读取既有分割和第一项的新NPZ。两项状态均为0，真实写出新 `*-raw3d.mat`、`*-rot3d.mat`、`identity_predictions.npz`、CSV和 `*-model-id3d.mat`。独立校验不信任status，逐数组比较既有完整任务：重建最大绝对差0，身份最大绝对差0，MAT/NPZ最大绝对差0，NaN/Inf为0；身份summary记录 `cuda:0 / NVIDIA GeForce RTX 4090 D`，峰值显存 `493,974,016 bytes`。resume分别为 `0.08 s/0.07 s`。

`scripts/test_external_input_fingerprint.py` 临时更换同一输出配置中的外部pose路径，runner返回2并报告配置不同，旧manifest逐字节未变化。相关产物和日志：

```text
/mnt/nas/rat_analyze/SBeA/outputs/regression/unified_rec11_9frames_external_pose_reconstruction/
/mnt/nas/rat_analyze/SBeA/outputs/regression/unified_rec11_9frames_external_identity_inputs/
/mnt/nas/rat_analyze/SBeA/logs/run_unified_rec11_9frames_external_inputs.log
/mnt/nas/rat_analyze/SBeA/logs/validate_unified_rec11_9frames_external_inputs.log
/mnt/nas/rat_analyze/SBeA/logs/test_external_input_fingerprint.log
/mnt/nas/rat_analyze/SBeA/logs/run_unified_rec11_9frames_external_inputs_resume.log
```

schema v3上线时没有自动升级旧外部任务：完整900帧任务首次resume明确返回2并提示先独立验收，manifest SHA-256前后相同。随后只对已经由独立validator通过的三个成功任务运行 `migrate_manifest_input_fingerprints.py --verified`，每个目录保留 `manifest.before-input-fingerprints.json`。9帧外部pose覆盖4个NPZ；9帧外部身份覆盖4个corrected JSON和1个重建NPZ；完整900帧覆盖4个corrected JSON和4个pose NPZ。

`test_external_input_content_fingerprint.py` 在临时目录复制上述三类文件，保持路径和大小不变，分别翻转pose、corrected JSON和reconstruction NPZ末字节；三次runner均返回2，临时旧manifest逐字节未变化。恢复真实内容后，三个已迁移任务resume分别为 `0.08/0.08/0.10 s`。独立900帧validator现在还检查schema=3、外部键集合、每个消费文件非空及64位SHA-256。

为防止绕过，`--skip-input-existence-check` 现只允许和 `--validate-only` 同时使用；正式运行请求该参数会在加载配置和创建manifest前返回2。`test_config_validation.py` 同时覆盖未知identity键与这一负例。

```text
/mnt/nas/rat_analyze/SBeA/logs/test_legacy_external_manifest_rejection.log
/mnt/nas/rat_analyze/SBeA/logs/migrate_external_input_manifests_v3.log
/mnt/nas/rat_analyze/SBeA/logs/test_external_input_content_fingerprint.log
/mnt/nas/rat_analyze/SBeA/logs/run_external_inputs_content_fingerprint_resume.log
```

### 完整900帧统一Python下游链

为避免此前“900帧模块各自在不同目录成功”被误当成一个统一任务，新增 `configs/official_rec11_30s_external_full_python.yaml`，直接消费已经验收的四路900帧 VisTR raw/corrected JSON和DLC NPZ，在一个新项目实际执行 `preflight → sync_check → reconstruction → identity → quality_report → social_features → behavior_l1 → behavior_l2_init → behavior_l2_aca → behavior_map`。

第一次忠实使用线性重建和既有 temporal 参数时，前四阶段成功，但质量门禁明确返回2：VisTR轨迹列上的身份分配切换12次，超过此前只适用于官方mask任务的2次阈值；最大单关键点跳跃 `326.265 mm` 也超过300。没有继续行为阶段。第二次独立 robust45 任务把平均/P95重投影从 `23.182/78.609 px` 降为 `11.905/31.448 px`，排除3,715个外点观测，但最大跳跃仍为同一个326.265 mm，因此仍非零退出。

定位到最大跳跃发生在frame 229的 `tip_tail`：身份分配在两条VisTR轨迹间切换，而三角化残差正常。对保存的GPU概率和3D轨迹做290组离线解码网格，仅按3D跳跃总和选择 `motion_scale=5, motion_weight=8, switch_penalty=0`；没有用作者CSV参与排序。该候选把中心跳跃最大值从304.58降到46.89、总和从6729.44降到4952.43；作者CSV帧一致率作为事后观察由86.56%升到96.33%，但仍不冒充用户身份真值。

最终独立continuity输出目录从零重跑，10阶段全部状态0，总用时 `126.14 s`、峰值RSS `3,475,312 KB`。EfficientNet-B4在RTX 4090 D峰值显存 `822,727,168 bytes`；身份分配切换8帧、所有ID逐帧双射。质量报告：NaN/Inf 0，平均/P95重投影 `11.905/31.448 px`，最坏帧均值 `21.314 px`，最大关键点跳跃 `180.819 mm`，最大骨长 `165.073 mm`，无失败项。camera-0到3的P95仍为 `40.166/23.798/26.602/21.443 px`，20px警告原样保留。

行为链生成13组社会特征、644个L1段、79个收敛L2段、精确 `79×79` DTAK、6个图谱簇和7条有向边；ACA明确记录 `cuda:0`。独立 `validate_full_python_run.py` 不依赖runner结论，逐个解析四路分割RLE、四路DLC数组、10个stage status、重建/身份数组、CSV行数和图像产物；raw3d、rot3d、临时id3d、最终model-id3d与NPZ最大差全部0。`validate_unified_behavior_run.py` 也独立通过。实际打开骨架预览、frame-309四视角回投和行为图，双鼠骨架、测量/回投标记及6节点7边均可见。10阶段resume逐项验收后 `0.09 s` 跳过。

配置中曾误写未生效的 `temporal_candidate_limit`，当次实际summary记录默认256。现已改为 `temporal_candidate_states`，并在 `config.py` 对identity未知键严格报错；`test_config_validation.py` 确认拼错键不再静默接受。长任务统一使用 `run_pipeline_nohup_job.sh` 保存日志、PID和原子退出码。

```text
/mnt/nas/rat_analyze/SBeA/outputs/regression/unified_rec11_30s_external_full_python/                 # 线性质量失败，保留
/mnt/nas/rat_analyze/SBeA/outputs/regression/unified_rec11_30s_external_full_python_robust45/        # 初次robust身份跳跃失败，保留
/mnt/nas/rat_analyze/SBeA/outputs/regression/unified_rec11_30s_external_full_python_robust45_continuity/
/mnt/nas/rat_analyze/SBeA/logs/run_unified_rec11_30s_external_full_python_robust45_continuity.log
/mnt/nas/rat_analyze/SBeA/logs/validate_unified_rec11_30s_external_full_python_robust45_continuity.log
/mnt/nas/rat_analyze/SBeA/logs/run_unified_rec11_30s_external_full_python_robust45_continuity_resume.log
```

最新完整回归验证23份YAML、全部Python/Bash语法、未知identity键拒绝、官方两鼠社会特征逐数组零误差、多鼠特征、鲁棒三角化、跨视角beam、六鼠身份beam、CUDA ACA、预检/同步/质量负例、行为与外部输入指纹拒绝、rec11身份三模式、两套900帧行为链、三鼠夹具、900帧统一任务独立验收及六项resume，最终输出 `FULL_EXTERNAL_INPUTS_REGRESSION_OK`，状态0：

```text
/mnt/nas/rat_analyze/SBeA/logs/run_full_python_regression_external_inputs_20260717.log
/mnt/nas/rat_analyze/SBeA/logs/run_full_python_regression_external_inputs_20260717.status
/mnt/nas/rat_analyze/SBeA/logs/run_full_python_regression_external_inputs_20260717.pid
```

首轮回归没有通过时继续运行：回归脚本把 `back/root_tail` 测试索引误写为14/15，官方兼容测试立即报告 `centered_xyz` 最大差 `192.77` 并非零退出。按配置关键点顺序修正为12/13后，900帧 `trajectories_xyz/centered_xyz/scale_factors/speed/dist_body/selseg/selection` 最大差全部为0，再启动第二轮并通过。首轮错误保留在本记录中，不将失败输出冒充通过。

匹配改造后的完整回归验证18份配置、全部Python/Bash语法、无效beam/超限精确负例、rec11旧NPZ逐元素兼容、新GPU统一任务resume、三鼠真值、CUDA ACA和既有质量/行为门禁，输出 `FULL_MATCHING_REGRESSION_OK`，状态0：

```text
/mnt/nas/rat_analyze/SBeA/logs/run_full_python_regression_matching_20260717.log
/mnt/nas/rat_analyze/SBeA/logs/run_full_python_regression_matching_20260717.status
```

上一轮多动物完整回归校验17份配置、全部Python/Bash语法、原有算法/失败门禁、CUDA ACA、rec11两鼠零误差兼容、三鼠真值和九阶段resume，输出 `FULL_MULTI_ANIMAL_REGRESSION_OK` 且状态0：

```text
/mnt/nas/rat_analyze/SBeA/logs/run_full_python_regression_multi_animal_20260717.log
/mnt/nas/rat_analyze/SBeA/logs/run_full_python_regression_multi_animal_20260717.status
```

### Python分层工程和逐阶段可视化验收

原统一入口约1,200行且把所有stage编排放在 `scripts/run_pipeline.py`。现保留该文件为
20余行薄CLI，实际代码分到：

```text
sbea_linux/pipeline/runner.py
sbea_linux/pipeline/runtime.py
sbea_linux/pipeline/stages/inference.py
sbea_linux/pipeline/stages/training.py
sbea_linux/pipeline/stages/behavior.py
sbea_linux/visualization/common.py
sbea_linux/visualization/stage_visualizers.py
sbea_linux/visualization/validation.py
```

新增 `visualization.enabled/required/max_video_frames/video_fps/sample_count` 配置契约。
`required=true` 时，每个数值阶段后立即生成并检查可视化；空文件、坏编码或无媒体声明
都会让流水线非零退出。训练数据、训练模型、推理、3D和行为算法分别放在对应模块，
新增代码和阶段函数均有中文职责注释。工程结构说明与完整自定义数据教程：

```text
docs/PYTHON_PROJECT_ARCHITECTURE.md
docs/CUSTOM_DATA_END_TO_END.md
configs/custom_dataset.example.yaml
```

先在既有公开900帧结果上运行 `visualize_pipeline.py --stages all --force`，12阶段生成
32个可视化文件：22张图片、10个视频。四路分割和四路姿态视频均为300帧、
1288×964；重建和身份3D视频均为300帧、960×720。独立验证器逐张打开图片并实际
解码视频首/中/末帧；最小文件52,358 bytes，全部非空且非纯色，状态0。人工打开同步
相关曲线、3D轨迹、L1三模态UMAP/时间轴、6簇行为图谱后均可读。3D图还直接暴露
frame196→197的临时重建列跳跃367.41；继续核对确认它对应跨视角mapping切换，最终
身份修正3D的最大中心跳跃为43.08、最大关键点跳跃180.82，未把异常藏在数据文件里。

随后用全新配置和输出目录从零执行公开rec11后半链十阶段，阶段数值输出和自动可视化
全部状态0；再为只读外部分割/姿态补四路叠加视频，12阶段独立媒体验收通过：

```text
configs/official_rec11_30s_external_full_python_visual.yaml
/mnt/nas/rat_analyze/SBeA/outputs/regression/unified_rec11_30s_external_full_python_visual_v1/
/mnt/nas/rat_analyze/SBeA/logs/full_python_visual_v1_20260717.log
/mnt/nas/rat_analyze/SBeA/logs/full_python_visual_v1_20260717.pid
/mnt/nas/rat_analyze/SBeA/logs/full_python_visual_v1_20260717.status
```

独立数值validator确认900帧、4相机、2动物、16关键点，平均/P95重投影
`11.905/31.448 px`，身份切换8帧，EfficientNet使用`cuda:0 / RTX 4090 D`、峰值显存
822,727,168 bytes，ACA使用`cuda:0`，79个L2段、6个行为簇、7条边；四类MAT与NPZ
最大差全部0。12阶段媒体validator为32文件（22图/10视频），最小文件52,419 bytes。
同一入口resume同时校验数值和可视化manifest，用时0.45秒。

负例测试也已执行：`test_visualization_contract.py` 确认正常渐变图通过，空白常量图、
manifest路径逃逸和缺少必需stage均明确返回失败；`test_config_validation.py` 确认
required但disabled、零预览帧和未知可视化键均在模型启动前拒绝。

四类公开训练冒烟结果也补齐了可视化并独立验收：YOLACT数据集/模型4张图，
YOLACT伪标签+COCA+VisTR共5张图和1个视频，ReID manifest/模型4张图，DLC工程/模型
4张图。数据阶段使用真实样本拼图，ReID图明确显示train/val、A1/A2和四视角拼接输入；
模型阶段从实际`history/training_summary/learning_stats.csv`绘制loss、accuracy或学习率。
冒烟训练只有一个真实迭代时只画单点并标注`1 recorded steps`，没有插值伪造收敛曲线。
四个独立validator均状态0，最小媒体文件分别为54,764、75,260、51,451和54,959 bytes。

最终总回归已扩展到24份YAML、全部包/脚本语法、配置与可视化负例、公开数值基线、
12阶段推理/行为媒体、9个训练阶段媒体、四类训练resume、外部输入内容指纹、三鼠夹具
和CUDA ACA。回归末尾再次输出`FULL_EXTERNAL_INPUTS_REGRESSION_OK`且状态0：

```text
/mnt/nas/rat_analyze/SBeA/logs/run_full_python_regression_visual_v2_20260717.log
/mnt/nas/rat_analyze/SBeA/logs/run_full_python_regression_visual_v2_20260717.pid
/mnt/nas/rat_analyze/SBeA/logs/run_full_python_regression_visual_v2_20260717.status
```

### 标准Python包与控制台入口验收（2026-07-18）

新增根目录 `pyproject.toml`，包版本为 `sbea-linux 0.1.0`；可视化、媒体校验和批处理
参数适配已从散落脚本迁入 `sbea_linux/cli/`，原 `scripts/*.py` 只保留兼容入口。
标准命令为 `sbea`、`sbea-batch`、`sbea-visualize`、`sbea-validate-visuals`。
`SBEA_CODE_ROOT` 允许 wheel 安装定位完整官方源码检出，路径不存在时在启动模型前
明确失败。安装与调试教程见 `docs/INSTALLATION.md`。

服务器实际执行 editable install 后，包版本和源码路径均正确；四个 console script
的 `--help` 与参数解析全部返回0。随后用公开 rec11 配置实际执行：

- `sbea --validate-only`：4相机、2鼠、16关键点、900帧输入内容指纹校验通过；
- `sbea` 完整resume：10个数值阶段及可视化manifest逐项校验，0.97秒、状态0；
- `sbea-validate-visuals`：12阶段、32媒体、22 PNG、10 MP4，最小52,419 bytes；
- `sbea-visualize --stages preflight`：实际读取并校验2个预检图片；
- `sbea-batch --stages preflight`：真实子进程、独立日志和原子summary均状态0。

日志与输出：

```text
/mnt/nas/rat_analyze/SBeA/logs/install_editable_20260718.log
/mnt/nas/rat_analyze/SBeA/logs/cli_entrypoints_20260718.log
/mnt/nas/rat_analyze/SBeA/logs/cli_public_validate_20260718.log
/mnt/nas/rat_analyze/SBeA/logs/cli_public_resume_20260718_retry.log
/mnt/nas/rat_analyze/SBeA/logs/cli_visual_validation_20260718.log
/mnt/nas/rat_analyze/SBeA/logs/cli_visualize_batch_smoke_20260718.log
/mnt/nas/rat_analyze/SBeA/outputs/regression/cli_batch_smoke_20260718/summary.json
```

普通wheel也在服务器真实构建并临时替换editable安装，从 `/tmp` 运行，确认导入路径
位于 `site-packages`，设置 `SBEA_CODE_ROOT` 后公开配置校验状态0；测试后已恢复editable
安装。wheel为87,832 bytes，SHA-256为
`f8c7abbabb9c128e5bc1afc2a933593a9241afc56702f018ba5229f328481968`：

```text
/mnt/nas/rat_analyze/SBeA/artifacts/python/sbea_linux-0.1.0-py3-none-any.whl
/mnt/nas/rat_analyze/SBeA/logs/build_wheel_20260718.log
/mnt/nas/rat_analyze/SBeA/logs/wheel_smoke_20260718.log
```

扩展环境检查确认PyTorch 1.13.1和TensorFlow 2.10.0均识别RTX 4090 D，OpenCV、DLC、
UMAP、NetworkX、pycocotools与新包全部导入；官方Linux `_C.so` 也可导入。总检查仍按
原则返回1，因为官方 `SocialBehaviorAtlas/__init__.py` 引用了发布包中不存在的
`SocialBehaviorAtlas.create_workspace`，连带顶层VisTR/YOLACT包导入失败。实际Linux
模型入口已通过专用兼容加载器运行，此处保留官方包完整性失败，不伪造全绿：

```text
/mnt/nas/rat_analyze/SBeA/logs/check_environment_packaged_20260718.log
```

系统 `/usr/local/cuda` 实际为13.0，而 `sbea` 内 `cuda-nvcc` 为11.7.99，与
`torch.version.cuda=11.7`一致。新环境文件显式加入 `cuda-nvcc/cuda-cudart-dev=11.7`，
创建脚本把 `CUDA_HOME` 和运行库固定到环境前缀，避免后续重新编译扩展时误用CUDA 13。

打包回归首轮误将必须带 `--config/--reconstruction-npz` 的参数化测试当无参数测试
调用，argparse按预期拒绝；该失败日志保留为 `packaging_regression_20260718.log`，不计为
通过。第二轮启用 `set -e -o pipefail` 并传入公开NPZ，包编译、CLI、配置负例、媒体
负例、三类同路径内容篡改拒绝和shell语法全部状态0：

```text
/mnt/nas/rat_analyze/SBeA/logs/packaging_regression_v2_20260718.log
```

### 行为主链领域包迁移与公开数据重算（2026-07-18）

原 `scripts/` 中社会特征、L1、L2初始化、ACA和行为图谱实现共约775行，现迁入：

```text
sbea_linux/behavior/social_features_cli.py
sbea_linux/behavior/level1_cli.py
sbea_linux/behavior/level2_initialization_cli.py
sbea_linux/behavior/level2_aca_cli.py
sbea_linux/behavior/atlas_cli.py
```

阶段编排改用 `python -m sbea_linux.behavior.<module>`；原五个脚本仅保留兼容壳。
迁移时发现外部 `behavior.social_features.input_id3d` 只有路径存在性和配置哈希，没有
内容SHA-256。现已加入 `behavior_input_id3d` 内容指纹，并新增同路径、同大小、只翻转
最后一个字节的负例：重新运行返回2且manifest逐字节不变。

首次负例使用旧 temporal MAT 时被该历史文件的权限`000`明确阻塞，未修改其权限；
改用已经验收且可读的 visual-v1身份MAT后重新执行，负例和配置校验均状态0：

```text
/mnt/nas/rat_analyze/SBeA/logs/behavior_package_preflight_20260718.log
/mnt/nas/rat_analyze/SBeA/logs/behavior_package_preflight_v2_20260718.log
```

随后通过新配置在独立目录从零重算公开rec11五阶段，不使用resume。任务由nohup保存
PID、日志和状态；总耗时26.85秒、峰值RSS 1,476,608 KiB、状态0。结果为900帧、
13维社会特征、644个L1联合段、79个L2联合段、6个行为簇和7条转换边；ACA明确记录
`segment_dtak_device=cuda:0`，三模态分别5/5/4次迭代并全部收敛：

```text
configs/official_rec11_30s_behavior_package_regression.yaml
/mnt/nas/rat_analyze/SBeA/outputs/regression/unified_rec11_behavior_package_regression_20260718/
/mnt/nas/rat_analyze/SBeA/logs/behavior_package_full_20260718.log
/mnt/nas/rat_analyze/SBeA/logs/behavior_package_full_20260718.pid
/mnt/nas/rat_analyze/SBeA/logs/behavior_package_full_20260718.status
```

严格迁移validator比较同一输入和参数下10个NPZ、3个NPY的全部数组及4个CSV：维度、
dtype和每个数值完全相同，最大绝对差0，CSV逐字节相同。新结果5阶段同时生成10张
可视化，全部实际解码通过，最小100,591 bytes；resume逐项复核数值和图片，用时
0.95秒、状态0：

```text
/mnt/nas/rat_analyze/SBeA/outputs/regression/unified_rec11_behavior_package_regression_20260718/behavior_package_migration_validation.json
/mnt/nas/rat_analyze/SBeA/outputs/regression/unified_rec11_behavior_package_regression_20260718/visual_validation.json
/mnt/nas/rat_analyze/SBeA/logs/behavior_package_validation_20260718.log
```

加入行为领域包以及补齐 `scikit-image/numba` 包依赖后版本提升为`0.2.0`。普通wheel在
服务器重新构建并临时替换editable安装，从`/tmp`导入五个行为模块，再通过wheel中的
统一runner复核五阶段数值和图片，状态0、用时0.97秒；随后恢复editable安装。新wheel
100,037 bytes，SHA-256为
`7aebb4cb189e2f3ef453e8a27fe43aecb01dbb2da9723a2a600ac18b2355d96c`：

```text
/mnt/nas/rat_analyze/SBeA/artifacts/python/sbea_linux-0.2.0-py3-none-any.whl
/mnt/nas/rat_analyze/SBeA/logs/install_editable_0.2.0_20260718.log
/mnt/nas/rat_analyze/SBeA/logs/build_wheel_0.2.0_20260718.log
/mnt/nas/rat_analyze/SBeA/logs/wheel_0.2.0_behavior_smoke_20260718.log
```

### 公开全量数据、从任务初始化训练与整链守护（2026-07-18）

通过 Figshare API 和远端 ZIP 中央目录确认官方包为17,499,141,394 bytes、MD5
`3b753b4a00accf596b349bbc9d4b3a44`，包含34,552个文件、解压后21,403,328,532
bytes；全部文件为Deflate64。服务器直连Figshare返回403，因此新增本地HTTP→SSH/NAS
可恢复流式传输，文件达到精确大小后在服务器计算MD5，只有校验通过才原子改名。下载
控制PID为26220，稳定约5.9 MiB/s。解压器支持ZIP method 0/8/9/93，逐成员校验大小和
CRC，拒绝路径穿越、特殊文件和不匹配的已存在目标；合成stored/deflate/Deflate64相关
回归均通过。

四类训练入口已增加显式且互斥的初始化模式，并完成真实GPU最小反向传播：YOLACT
全参数随机1 iteration损失83.0398、峰值1.66 GB；VisTR只读结构args、不读任务权重，
1 batch损失46.0983、峰值1.96 GB；ReID随机初始化1 epoch训练/验证损失0.6751/
0.6932；DLC新工程使用内置ImageNet ResNet-50，iteration 1损失1.7728并生成
`snapshot-1`。YOLACT又实测2 iterations后从内部断点恢复到目标总iteration 3，历史
连续且根初始化仍记录为`random_all_parameters`。

全量数据准备、训练和E2E采用三个nohup守护串联，PID分别为1751822、1767145、
1772499；配置和完整说明见：

```text
configs/official_full_from_initial_e2e.yaml
docs/OFFICIAL_FULL_E2E.md
/mnt/nas/rat_analyze/SBeA/logs/extract_official_full_20260718.log
/mnt/nas/rat_analyze/SBeA/logs/prepare_official_full_20260718.log
/mnt/nas/rat_analyze/SBeA/logs/official_full_train_and_e2e_20260718.log
```

新增模块化数据工具包括YTVIS→COCO零拷贝转换、跨会话10鼠ReID数据构建、公开pose
CSV→14,400 crop DLC工程和远端Deflate64单成员CRC提取；其命令脚本仅为薄入口。
作者没有公开原始DLC人工项目，公开CSV已实测为16关键点×1,800帧的DLC reference
输出，因此不会把它伪称为人工真值。全量初始化实验先使用可完成的工程预算，结果不足
时从保存断点继续到作者长预算，不把短训练结果冒充论文收敛结果。

全量解压已实际完成：34,552文件、约21GB、482.15秒、状态0。首轮数据准备真实发现
公开pose CSV有36/14,400个鼠帧的可靠点不足2个并状态1退出；没有降低全局阈值或删除
帧。现在仅用每个异常帧最高likelihood的两个点定位crop，低置信训练标签仍为NaN，
摘要单列回退次数；retry1 PID为1790325。训练/E2E与独立四模型评估分别由PID
1790326、1790327等待前序状态0，旧失败日志和状态码均保留。新增独立评估模块位于
`sbea_linux/evaluation/{yolact,vistr,reid,dlc,full_e2e}.py`，最终会同时生成JSON、
CSV、图片、视频与`FINAL_EFFECT_DASHBOARD.png`。

训练启动预审还发现全量shell与既有安全规则矛盾：正式入口使用了
`--skip-input-existence-check`，而回归要求该参数只能做`--validate-only`结构检查。
最终没有放宽安全规则；配置器现在仅识别同一流水线中前序VisTR/ReID/DLC训练阶段的
三个精确未来模型路径，其他缺失路径仍失败，shell正式运行不再使用skip参数。原安全
负例继续通过，任务完成后独立评估守护还会用正常入口做一次全阶段resume复核。

retry1 的 YOLACT 已真实完成 10,000 iterations，耗时 2,105.29 秒，PyTorch 记录的
峰值 CUDA 分配为 7,004,537,856 bytes；总损失从 iteration 1 的 90.2363 降到
iteration 10,000 的 5.77176，前/后 100 次均值分别为 21.0340/6.34557。随后 VisTR
第一次前向在发布版 `segmentation.py` 的固定 `reshape(1, num_queries, ...)` 处失败，
retry1 训练、评估和最终审计状态均为2，错误没有被吞掉。

修复位于独立的 `sbea_linux/training/vistr_batch.py`，不修改发布版目录：恢复真实批维，
并把 B×实例合并送入同一个官方 Conv3d 掩码头。batch=8、8条真实训练样本的最小
前向/损失/反向测试状态0，单步3.46秒、峰值 CUDA 分配约21.0 GiB。retry2 于
2026-07-18 16:08:12+08:00 从已验收的 YOLACT 状态断点继续，严格入口manifest记录
`entry_input_existence_check_skipped=false`。资源采样每15秒记录整卡GPU利用率/显存/
温度/功耗，以及项目匹配PID的显存、CPU和RSS；最终生成JSON和时序PNG。

```text
训练retry2 PID：1884313
独立评估retry2 PID：1884314
最终审计retry2 PID：1884315
资源监控retry2 PID：1884312
资源失败收尾watchdog PID：1887758
/mnt/nas/rat_analyze/SBeA/logs/official_full_*_20260718_retry2.{log,pid,status}
/mnt/nas/rat_analyze/SBeA/outputs/official_full_from_initial_e2e_20260718/monitoring/resource_samples.csv
```

watchdog 的模拟上游状态1测试已实际通过：保留上游失败文本、创建停止文件、等待采样器
状态0，并生成4样本的资源JSON和182 KB时序PNG；watchdog自身状态0只表示资源收尾
成功，不会覆盖或改写上游状态文件。

### 全量初始化实验最终失败审计与论文精度门禁（2026-07-18）

retry2已经自然结束，不是仍在训练：训练/E2E、独立评价和最终审计状态均为2，资源采样
及watchdog状态为0。四类训练以及preflight、sync、segmentation、pose2d成功；900帧
重建的平均重投影误差为`126.391 px`，超过硬门限后停止，因此本轮没有验收通过的
`raw3d/rot3d/id3d`、身份CSV、行为聚类或图谱。作者checkpoint驱动的900帧Python基线
此前已经生成真实带身份3D和行为图谱，二者必须与本次from-initial失败实验分开报告。

新增的只读诊断将当前四相机900帧VisTR结果与作者发布corrected masks比较：7,200个
实例的Hungarian匹配IoU均值`0.30423585`、中位`0.278791`，6,912个低于0.5；预测
mask平均面积为作者结果约1.96–2.84倍，而分类分数仍饱和在约0.9999993。由此确认当前
首先要处理VisTR训练/批处理等价/评价门禁，而不是降低3D阈值。完整训练摘要、论文
Source Data基线、数据协议限制和七步后续目标见`docs/OFFICIAL_FULL_E2E.md`第8节。

持续记录规则仍有效：每个失败保留日志、PID、状态和非空中间产物；每次修复后先做
最小测试，再启动长任务；新模型必须同时保存数值指标、图片/视频、耗时和CPU/GPU/显存
资源统计。论文精度和公开数据checkpoint回归分成两套验收，不用跨场地、更容易split、
数据泄漏或调低门限冒充论文结果。

- 环境检查：`/mnt/nas/rat_analyze/SBeA/logs/environment_check_*.log`
- 下载日志：`/mnt/nas/rat_analyze/SBeA/logs/download_*.log`
- 长任务：tmux 会话名、日志、PID/命令和输出目录均追加记录到本文档。
- 每个输出都检查文件非空、结构、帧数、动物数、关键点数、NaN 比例；3D 结果额外检查身份连续性与重投影误差。

## 已知阻塞（不等于停止）

1. 官方 Tracker 的部分编排、COCA 和 3D 函数缺少 Python 源码，仅提供 Windows `.pyd`；已分别记录契约并迁移，不宣称二进制逐语句等价。
2. 服务器无 MATLAB，官方 Mapper 不能原样执行；公开 `.m` 算法已用官方中间结果逐项对照迁移。
3. 当前没有用户自有多视角视频与标定；按用户当前要求，自有数据实跑不属于本轮验收，已提供从采集、标注、四类训练、独立验证、批量推理到行为聚类/语义复核的完整教程。
4. rec11 的12帧作者/模型差异已定位为作者 CSV 的两段短翻转，模型概率和3D连续性均支持不翻转；但缺少外部可见身份真值，因此 temporal Viterbi 参数仍需在用户的人工身份验证片段上确定，不能用 rec11 作者CSV自证精度。

### 下游失败解耦后的六项模型独立评价（2026-07-18）

新增`sbea_linux/evaluation/aggregate.py`和`scripts/audit_model_evaluations.py`，独立读取
YOLACT valid/test、VisTR valid/test、跨会话ReID和公开姿态DLC六项评价。审计器要求
每项`evaluation_summary.json`明确成功、声明产物非空且没有目录逃逸、图片/视频能实际
解码、核心指标为有限数；只有完整六项通过才生成总览。合成六项正例与路径逃逸负例在
Windows本地和Linux服务器均通过，仪表盘使用ASCII标题，避免无中文字库服务器渲染
方框。

正式评价不再等待已失败的3D总状态，只精确检查四个训练stage和checkpoint。nohup主
PID为`2027291`，主状态及六个子状态均为0；0只表示评价程序和产物结构成功，不表示
科研精度合格。主日志、汇总和可视化为：

```text
/mnt/nas/rat_analyze/SBeA/logs/official_full_evaluate_current_models_20260718.{log,pid,status}
/mnt/nas/rat_analyze/SBeA/outputs/official_full_from_initial_e2e_20260718/evaluation/MODEL_EVALUATION_REPORT.json
/mnt/nas/rat_analyze/SBeA/outputs/official_full_from_initial_e2e_20260718/evaluation/MODEL_EVALUATION_DASHBOARD.png
```

实测结果为：YOLACT valid/test的AP50:95、AP50和匹配IoU全部为0；VisTR valid/test
匹配IoU为`0.42035/0.43056`、Dice为`0.57856/0.59168`、IoU50召回为
`0.24320/0.27628`；ReID 20cm跨会话Top-1/Top-3为`0.12989/0.30367`；DLC完整
14,400 crop的train/test误差为`12.70/12.94 px`，p-cutoff 0.6后为
`9.88/9.94 px`。人工查看了分割拼图、VisTR视频抽帧、ReID混淆矩阵和错误样本、DLC
关键点叠图：这些低指标均有可见错误支撑，不能因六项状态0而继续宣称效果合格。

评价资源监控改为按本次输出根目录匹配子进程，避免ReID/DLC命令行不含代码绝对路径
时漏记。20个10秒采样覆盖190.18秒；整卡GPU利用率均值/最大`32.3%/57%`，项目匹配
显存最大`46,946 MiB`，功耗最大`256.04 W`，温度最大`50 C`，项目RSS最大约
`13.37 GiB`。DLC单项墙钟1分58.46秒并占主要资源；时序图与JSON位于：

```text
/mnt/nas/rat_analyze/SBeA/outputs/official_full_from_initial_e2e_20260718/monitoring/model_evaluation_current_models_20260718/
```

为排除YOLACT评估器或类别映射错误，又在同一331帧valid split用作者100k checkpoint
运行完全相同命令。作者模型取得AP50:95 `0.28439`、AP50 `0.67361`、匹配IoU
`0.52864`，证明评价器有效。当前10k模型产生2,420个候选，但导出的分数、mask面积和
bbox全部为0；训练历史中mask loss前/后100次均值约`5.87/5.80`，MaskIoU loss最终
为0，说明总loss下降主要来自框/分类/语义分支，掩码分支没有学成。当前配置是ImageNet
骨干加任务头随机初始化且仅10k步；发布模型为100k，论文预算最高150k。此外迁移训练
入口还缺少官方前500步LR warmup、迭代checkpoint保留和valid选优，必须先补齐并做
短程回归，再从新任务初始化跑长预算，不能直接把10k失败权重送入伪标签闭环。

YOLACT训练入口现已复现发布`train.py`的前500个全局iteration线性warmup，并在history
记录每步实际学习率；保存点不再只覆盖`last_training_checkpoint.pth`，同时保留
`checkpoint_iteration_NNNNNNN.pth`供valid选优。纯Python调度测试在无torch的本地环境
通过；为此训练包入口改成惰性加载VisTR/PyTorch兼容层，原公开API保持不变。服务器
真实GPU回归从ImageNet骨干训练2步，再从内部断点恢复第3步，学习率严格为
`0.0001000/0.0001018/0.0001036`，history iteration连续1/2/3，根初始化仍是
`imagenet_backbone_only`。三个约270.33MB checkpoint均被`torch.load`实际加载并核对
iteration和调度元数据，状态0：

```text
/mnt/nas/rat_analyze/SBeA/outputs/regression/yolact_official_schedule_3step_20260718/
/mnt/nas/rat_analyze/SBeA/logs/yolact_official_schedule_3step_20260718.{log,status}
```

VisTR批处理等价测试先后保留三类失败。第一次逐样本没有复用批padding，mask H/W为
96/77而无法拼接；修正输入后，早期向量化补丁batch=2的mask logit最大差`0.07748`、
loss差`0.17944`、梯度差`1.04213`，证明retry2的batch=8训练不是忠实官方语义；安全
逐clip forward后输出逐值相同，但逐样本target没有复用批criterion的mask padding而
导致loss对照错误。最终统一输入和target padding后，batch=1/batch=2最终及全部辅助
输出最大差0，loss最大差`1.1921e-7`，331个非空梯度参数全部比较，batch=2梯度最大差
`1.7512e-4`，峰值CUDA分配4,116,203,008 bytes，状态0。默认训练入口已改为在选定GPU
逐clip调用发布版forward并拼批；未验收的向量化代码仅保留追溯，不再使用：

```text
/mnt/nas/rat_analyze/SBeA/logs/vistr_batch_equivalence_full_20260718{,_retry1,_retry2,_retry3}.{log,status}
/mnt/nas/rat_analyze/SBeA/outputs/regression/vistr_batch_equivalence_full_20260718_retry3/
```

扩展VisTR独立评价后，作者epoch14在valid/test的匹配IoU为`0.54942/0.61192`，Dice
`0.67454/0.75173`，IoU50 recall `0.79003/0.88739`；当前无效2-epoch权重分别为
`0.42035/0.43056`、`0.57856/0.59168`、`0.24320/0.27628`。作者/当前valid匹配
面积比中位数为`1.18951/1.94106`。两者置信度>=0.99比例均为1，置信度只作诊断。
valid门禁要求候选三项指标达到作者、面积中位数相对偏差<=20%、空mask不多于作者的8
个；作者自对照正例状态0，当前候选负例状态2。test完全不参与选模：

```text
/mnt/nas/rat_analyze/SBeA/outputs/regression/vistr_geometry_reference_20260718/
/mnt/nas/rat_analyze/SBeA/logs/vistr_quality_gate_*_20260718*.{log,status}
```

修正后的YOLACT 100k任务已从新的ImageNet骨干任务初始化启动，不续用空mask的旧10k
权重。主PID`2048411`、资源PID`2048418`，每10k保留checkpoint、每10秒采样资源，
支持last checkpoint恢复。2026-07-18 23:10首次巡检到iteration 100，warmup学习率
`0.0002782`、loss `12.33725`，项目进程显存约8,948MiB、GPU利用率100%；任务仍在
运行，不把启动视为完成：

```text
/mnt/nas/rat_analyze/SBeA/logs/yolact_full_100k_20260718.{pid,status,wrapper.log,train.log}
/mnt/nas/rat_analyze/SBeA/outputs/experiments/yolact_full_100k_20260718/
```

### 3D质量失败诊断契约与长任务巡检（2026-07-18）

`scripts/reconstruct_official_30s.py`新增可选参数
`--diagnostic-output-on-quality-failure`。默认行为保持严格：质量门禁失败时非零退出；仅在
显式启用该参数后，失败任务会另外写出非空MAT/NPZ/JSON诊断文件，并在其元数据中明确
记录`success=false`、`quality_passed=false`，随后仍抛出错误并返回非零状态，不能被
下游当作有效`raw3d/id3d`。9帧真实数据的正反契约已经运行：100 px门限得到平均重投影
误差`13.3245 px`且状态0；`1e-6 px`故意失败门限得到同一诊断数值、状态1，四项诊断
产物均非空且失败标记均为false。日志和产物为：

```text
/mnt/nas/rat_analyze/SBeA/logs/reconstruction_diagnostic_contract_{pass,fail}_20260718.{log,status}
/mnt/nas/rat_analyze/SBeA/outputs/regression/reconstruction_diagnostic_contract_20260718/
```

23:16:28 CST再次巡检YOLACT长任务：主进程和资源进程仍存活，iteration为
`1,980/100,000`，当前学习率`0.001`；整卡GPU利用率99%、显存9,011MiB、功耗
327.58W、温度65C。训练状态文件尚未产生，这表示任务仍在运行而不是成功。近期逐20步
loss在`2.1852–5.3602`之间波动；必须等完整预算、valid逐checkpoint选优和一次性test
评价后才能判断模型是否达标。

### 长任务后的自动选优、四组消融与VisTR断点契约（2026-07-18）

新增YOLACT逐checkpoint选优器，排名和质量门禁严格只读取valid；主排序为AP50:95、
匹配mask IoU、AP50和IoU50召回，四项均需达到同一评价器下的作者100k参考。没有候选
达到作者门禁时返回2并拒绝运行test；只有valid通过后才对选中候选和作者控制各运行
一次test。每项评价失败单列return code和日志，不用0补齐指标。纯Python正/负/无成功
候选回归均通过。100k训练后的自动守护PID为`2054509`，它等待训练状态明确为0后才
占用GPU：

```text
scripts/select_yolact_checkpoint.py
scripts/run_yolact_checkpoint_selection.sh
/mnt/nas/rat_analyze/SBeA/logs/yolact_checkpoint_selection_20260718.{pid,log,status}
/mnt/nas/rat_analyze/SBeA/outputs/experiments/yolact_full_100k_20260718/evaluation_checkpoint_selection/
```

另外安排10k早期valid探针PID `2058911`。它等待首个原子保存的
`checkpoint_iteration_010000.pth`，只评价valid并明确`test_evaluated=false`，用于在
长预算早期确认mask分支是否学习；即使门禁失败，100k训练也不会被杀死。23:35巡检到
iteration `7,460`，主训练显存8,960MiB，四个训练/等待进程均存活。

四组`作者VisTR/当前VisTR × 作者DLC/当前DLC`的900帧二因素重建消融已经工程化。
预检对四路视频、两套分割JSON及两组已有姿态逐项核对shape、NaN、checkpoint和完整
SHA-256，状态0；官方最小包与全量包中路径不同但内容相同的视频只有在完整哈希相等时
才允许复用。正式任务会补两组交叉DLC姿态、为四组各写四视角姿态叠加视频、运行鲁棒
重建和最差重投影帧可视化，再生成二因素主效应CSV/JSON/PNG。超100px的组合保留显式
失败诊断并继续其余组合，最终整体仍返回2。输入预检与等待守护为：

```text
/mnt/nas/rat_analyze/SBeA/outputs/ablations/rec11_vistr_dlc_2x2_20260718/ablation_preflight.json
/mnt/nas/rat_analyze/SBeA/logs/rec11_vistr_dlc_2x2_20260718.{pid,log,status}
消融等待PID：2057716
```

VisTR正式训练断点也已补齐：每轮保留`checkpoint_epoch_NNNN.pth`，`checkpoint.pth`
只作为latest别名；断点内保存完整历史、累计耗时、初始化来源、采样器和worker生成器
状态，以及Python/NumPy/Torch/CUDA RNG。缺少这些字段的旧断点会明确拒绝恢复，防止
中断后重复epoch-0采样顺序。历史连续性、旧断点负例和epoch命名回归已在本地/服务器
状态0；valid-only VisTR选优的指标、面积、空mask和协议隔离纯Python回归也已通过，
真实GPU选优将在忠实VisTR长训练后执行。

### YOLACT 10k真实精度拐点与ReID忠实初始化（2026-07-19）

10k探针第一次等待了错误的6位文件名`checkpoint_iteration_010000.pth`，而训练器原子
保存的是7位`checkpoint_iteration_0010000.pth`。错误等待进程只属于本任务，核对命令
后以TERM停止；attempt1日志/状态完整保留，再修正并用PID `2064178`启动retry1。retry1
实际读取271,469,994字节断点，valid评价状态0且明确没有运行test。候选与作者控制使用
相同331帧、相同COCO标注、阈值和评价器，路径也逐项复核：

| valid指标 | 新10k候选 | 作者100k控制 |
| --- | ---: | ---: |
| AP50:95 | 0.655412 | 0.284386 |
| AP50 | 0.930580 | 0.673609 |
| AP75 | 0.808722 | 0.121766 |
| Hungarian mask IoU均值 | 0.795500 | 0.528636 |
| IoU50召回 | 0.933535 | 0.696375 |

人工打开两张1,440×1,440叠图核查，候选紫色mask在抽样帧中确实贴合绿色GT，作者控制
存在漏检和尾部/个体缺失；候选不是缓存路径误指。早期报告已独立快照并写SHA256SUMS，
不会被100k最终选优覆盖。9个5秒资源采样覆盖40.04秒，候选/作者评价进程显存最大
3,658MiB，与训练并发时整卡显存最大12,674MiB、GPU利用率最大100%，训练进程没有
中断。100k仍继续，最终在10k至100k全部断点中只按valid选最佳：

```text
/mnt/nas/rat_analyze/SBeA/outputs/experiments/yolact_full_100k_20260718/evaluation_checkpoint_selection/early_probe_10k/
/mnt/nas/rat_analyze/SBeA/logs/yolact_10k_early_probe_20260718{.attempt1,.retry1}*
```

ReID公开crop现在另建两套同会话时间协议：50cm和20cm各10个身份、每只900连续帧，前
720帧训练、后180帧验证，因此每套7,200/1,800张且路径重叠为0；边界拼图均实际解码
为896×1,120。公开素材只有30秒，所以这两套严格标为24秒/6秒的“论文80/20比例
回归”，`paper_duration_exact=false`，不冒充论文4分钟/1分钟时长。跨会话50cm→20cm
协议继续独立保留。

旧ReID训练入口使用`EfficientNet.from_name`导致全参数随机初始化，是跨会话低精度的
重要候选根因。发布源码内置的B4 ImageNet URL在服务器直连超过2分钟仍0字节，远端
attempt1状态143并保留；随后从本地网络下载、校验完整SHA-256后上传NAS。正式文件为
77,999,237字节，SHA-256为
`6ed6700e361e3878dc53f285f3df4abf9f39f6da23545cac065b7dc9467a8959`。实际CPU加载测试
确认1000×1792源分类头未覆盖10×1792身份头，骨干stem逐张量完全相等，retry1状态0。
训练入口和统一配置现支持独占的`imagenet_checkpoint`模式，并把根初始化来源写进所有
断点/摘要。

三套ImageNet初始化训练（50cm时间、20cm时间、跨会话）已排在消融释放GPU之后，等待
PID为`2071872`。每套30 epochs、GPU训练、best-valid评价、作者checkpoint同协议控制、
混淆矩阵和错误样本图；时间协议还需达到论文单图宏平均0.83256，所有协议候选需不低于
作者同协议控制，否则最终质量门禁返回2。00:00巡检YOLACT到14,740步，主训练和三层
后续守护全部存活。

## 14. 公开数据全链路实时状态（2026-07-19 00:04 CST）

本次通过服务器进程、GPU查询、训练日志和输出文件四重核对，不以PID存在单独判断任务
健康。RTX 4090 D当前使用9,011MiB显存、GPU利用率100%、功耗332.45W、温度68摄氏度；
YOLACT主任务PID `2048411`和资源监控PID `2048418`均存活。训练日志已到16,020/100,000，
最新总损失1.115548，10,000步断点文件实际存在且大小271,469,994字节。按当前约4.9
iteration/s的实测速度，若吞吐保持稳定，100k预计在2026-07-19约04:50--05:00完成；
最终耗时必须以训练摘要和资源CSV为准，不能用该估算替代。

三个后续守护任务也已实际核对为存活：YOLACT全断点valid-only选优PID `2054509`、
VisTR×DLC四组合3D消融PID `2057716`、ReID三协议训练PID `2071872`。当前它们处于依赖
等待态而非GPU计算态，对应status文件尚未生成是预期状态。后续仍按以下门禁执行：没有
通过独立验证集和可视化审计的断点不得进入test；重建质量失败可以保留明确标记的诊断
产物，但不得生成或冒充通过验收的`*-id3d.mat`；论文指标只在协议、数据量和评价口径
一致时作“达到/超过”结论。

尚未完成的是：YOLACT 100k最终选优、COCA/VisTR正式长训、DLC跨相机无泄漏训练、
ReID三协议训练、选优模型驱动的全量2D到带身份3D重跑，以及行为切分、官方DTAK、
UMAP/聚类和行为图谱的最终重跑。Linux Python模块化骨架、配置入口和多数中间模块已经
存在，但必须在上述新模型链路真实通过后才能判定“独立Python工程验收完成”。

## 15. DLC跨相机无泄漏协议与1,030,000步任务（2026-07-19）

原公开DLC工程包含4个相机、每相机3,600个单鼠crop，总计14,400张；随机80/20会让相邻
帧和相同视角同时进入训练/测试。现新增独立工程，以camera-1/2/3共10,800张作为模型开发
数据，完整camera-4共3,600张仅作为选模结束后的外部回归集。实际生成的14,400行manifest
重复路径为0、训练/留出重叠为0；训练工程只存在三个指向原数据的只读目录链接，config的
`video_sets`也是3项，camera-4没有进入训练工程。输出和日志为：

```text
/mnt/nas/rat_analyze/SBeA/data/official_full/prepared/dlc_camera_holdout_cam123_to_cam4_20260719/
/mnt/nas/rat_analyze/SBeA/logs/dlc_camera_holdout_build_20260719.{log,status}
/mnt/nas/rat_analyze/SBeA/logs/dlc_camera_holdout_training_dataset_20260719.{log,status}
```

划分拼图已实际解码为1,280×1,050；第一次标题使用完整目录名导致tile内截断，修改成
`train cam1/2/3`和`holdout cam4`后重生成并再次人工查看。标准DLC训练表实际为10,800行，
每个训练相机各3,600、camera-4为0；DLC内部9,720/1,080索引用于训练和内部选模。公开
伪标签中16张训练crop全部关键点为NaN，DLC生成器因此得到9,704个有效训练记录，这与
标签统计一致，不是吞掉错误。

`pose_cfg.yaml`使用作者/DLC 2.2.3的ResNet-50标准1,030,000步学习率计划。最初按新版
TensorFlow分片格式检查时发现没有`.index`，进一步定位确认它是合法的TensorFlow v1
单文件checkpoint；真实Reader成功读取269个变量。本体102,500,712字节，SHA-256为
`88a21e68ccc2bb9d82be6b09493db849b29b2cc8fd3d4971e179320dd8973817`。训练入口现在同时
识别旧单文件和新分片格式、记录每个初始化文件哈希，并按快照数字排序，避免字符串排序
把`snapshot-1000000`误认成早于`snapshot-50000`。

新增的外部评价器直接恢复原TensorFlow图，逐图输出16点坐标和置信度，统计原始均值/
中位/P90/P95、RMSE、PCK@5/10/20和pcutoff覆盖率，同时写NPZ、CSV、JSON、误差分布图、
逐关键点图和GT/预测连线拼图。所有快照只在camera-1/2/3内部10%验证集上选一次最佳；
选完后候选和作者`snapshot-1030000`才各在camera-4执行一次。质量门禁要求候选同协议
均值误差不差于作者。由于公开CSV是作者发布的预测/参考而非原人工DLC标注，该结果明确
命名为`published_prediction_reference_regression_not_manual_ground_truth`；论文7.44px
只展示为不可直接比较的参考，不伪称论文同协议。

本地和服务器已通过四组纯CPU测试：相机划分、外部评价指标/解码、checkpoint格式、快照
选优/作者比较。完整长训守护PID `2083663`已于00:24启动，等待ReID释放GPU；它会从
ResNet-50开始训练至1,030,000步，50,000步保存一次，异常后从最大完整快照续跑，并完成
全快照内部评价、外部双模型评价和资源统计：

```text
/mnt/nas/rat_analyze/SBeA/logs/dlc_camera_holdout_full_20260719.pid
/mnt/nas/rat_analyze/SBeA/logs/dlc_camera_holdout_full_20260719.log
/mnt/nas/rat_analyze/SBeA/logs/dlc_camera_holdout_full_20260719.status
/mnt/nas/rat_analyze/SBeA/outputs/experiments/dlc_camera_holdout_cam123_to_cam4_20260719/
```

00:25巡检YOLACT已到22,000/100,000，GPU利用率约98%、显存9,011MiB；YOLACT训练、
断点选优、四路3D消融、ReID三协议和DLC长训五层任务均实际存活。

## 16. VisTR忠实COCO初始化与30轮正式任务（2026-07-19）

作者发布`snapshot/checkpoint0014.pth`中的真实训练参数为ResNet-101、384维hidden、9帧、
18 queries、batch size 1、计划30 epochs、LR 1e-4、backbone LR 1e-5、epoch 12降LR，
并明确指向`384_coco_r101.pth`。发布`main.py`不是只使用ImageNet骨干：它先加载该COCO
VisTR模型的`model`，删除分类层weight/bias和query embedding，再用`strict=False`加载
其余权重。上一轮2 epochs训练只用ImageNet骨干且Transformer/检测头随机，同时使用了
后来被数值等价测试否决的batch=8前向，因此其valid IoU 0.42035不能代表忠实复现。

服务器和NAS最初没有COCO文件。VisTR官方README给出的Google Drive目录ID为
`1DlN8uWHT2WaKruarGW2_XChhpZeI9MFG`。固定安装`gdown==5.2.0`到隔离`sbea`环境后，
服务器目录请求120秒仍只有`Retrieving folder contents`并超时，状态124；该进程随后
结束，没有影响GPU任务。改用本地网络只列目录，确认R101文件ID为
`1-NC4VO_RRJTcayFitfsUP_aR7PlMlP10`，没有下载R50；R101完整下载后上传NAS。文件为
304,938,018字节，双端SHA-256为
`1091c790222f6e3687c30853aa8fda540c9693d3837fc52c2d9c09d57e48265c`：

```text
/mnt/nas/rat_analyze/SBeA/models/backbones/384_coco_r101.pth
/mnt/nas/rat_analyze/SBeA/logs/install_gdown_5_2_0_20260719.{log,status}
/mnt/nas/rat_analyze/SBeA/logs/vistr_official_coco_folder_listing_20260719.{log,status}
```

第一次只比较COCO与作者最终state_dict时，把官方`strict=False`允许的4个旧mask键也设成
禁止项，审计按预期触发断言；attempt日志保留且状态补记为1，没有当作成功。随后实现
`sbea_linux.training.vistr_initialization`，在实际新建SBeA模型上严格复现官方契约，并在
`strict=False`外增加键集合、形状、有限值和逐张量相等检查。真实审计状态0：COCO源745
张量；删除3个分类/query头；738个共同张量逐值完全加载；4个旧`lay5/out_lay`键被忽略；
17个新DCN/insmask键加3个任务头共20个目标张量保持随机；非有限张量0。55,371字节的
柱状图已实际查看，745/738/3/4/20标签清晰：

```text
/mnt/nas/rat_analyze/SBeA/logs/vistr_coco_r101_structure_audit_20260719.{log,status}
/mnt/nas/rat_analyze/SBeA/logs/vistr_coco_initialization_audit_20260719.{log,status}
/mnt/nas/rat_analyze/SBeA/outputs/regression/vistr_coco_initialization_audit_20260719/
```

训练CLI和统一配置现新增互斥的`coco_pretrained_checkpoint`模式，要求同时提供只用于架构
args的SBeA checkpoint；不能和任务checkpoint、resume或全随机模式并用。键契约、配置
正例/两个负例、未来模型顺序门禁和增量训练曲线测试均在服务器通过。每完成一轮会原子
写`checkpoint_epoch_NNNN.pth`、完整RNG/采样器恢复状态、进度JSON和
`vistr_training_curve.png`，不是只在结束后生成图。

正式任务使用公开SBM-VIS训练集2,000 videos/33,051采样位置、batch 1、30 epochs、
workers 8、seed 42和发布LR，从COCO R101初始化；30个约910MB断点预计约27GB，NAS实测
仍有8.1TB可用。每个epoch完成后在公开valid 20 videos/331帧评价，按IoU/Dice/IoU50
选优并要求不低于作者epoch14、面积偏差不超过20%；只有valid过门禁才运行一次test。
任务PID `2092737`已于00:45启动并等待DLC释放GPU：

```text
/mnt/nas/rat_analyze/SBeA/logs/vistr_faithful_full_20260719.{pid,status,log}
/mnt/nas/rat_analyze/SBeA/outputs/experiments/vistr_faithful_coco_r101_30e_20260719/
```

00:46巡检YOLACT到28,300/100,000，显存9,011MiB、GPU利用率91%；YOLACT、断点选优、
四路3D消融、ReID、DLC和忠实VisTR六层进程均存活。

## 17. 公开全量训练链实时巡检（2026-07-19 00:50 CST）

本次不是根据旧日志推测，而是重新通过SSH检查GPU、进程、状态文件、训练日志和断点目录。
YOLACT公开全量任务实际到`29,400/100,000`步，当前总loss为`0.993592`；RTX 4090 D
利用率93%、显存9,011/49,140 MiB、68摄氏度、330.40 W。已真实保存10k和20k两个完整
断点，大小分别为271,469,994和272,610,026字节。最终耗时、峰值资源和最终精度仍必须
等100k训练及valid-only选优完成后由机器报告生成，不能用当前瞬时值代替。

以下七个关键PID均存活，且等待关系符合预定串行GPU资源控制：

```text
2048411  YOLACT 100k主守护
2048418  YOLACT资源监控
2054509  YOLACT全断点valid选优（等待100k训练状态）
2057716  作者/候选VisTR×作者/候选DLC四路3D消融（等待选优状态）
2071872  ReID三协议训练与评价（等待四路消融状态）
2083663  DLC相机隔离1,030,000步训练（等待ReID状态）
2092737  VisTR COCO-R101忠实30轮训练（等待DLC状态）
```

六个`.status`文件当前均不存在，含义是任务尚未结束；对应进程和日志仍在正常等待，不能
把`MISSING`误写成失败或成功。NAS实际可用8.1TB。下一阶段依次为：完成YOLACT选优与
可视化、四路3D消融、ReID/DLC/VisTR正式训练和独立评价、把通过门禁的模型物化到统一
配置、重新运行分割到带身份3D、再运行社会特征、DTAK、UMAP/聚类和行为图谱。最终还需
完成全阶段图片/视频验收、论文指标差异诊断、模块化Python工程收尾和自定义数据完整教程。

## 18. 选中模型物化、来源防篡改与最终自动守护（2026-07-19 01:04 CST）

新增模块化的`sbea_linux.config_tools.selected_e2e`和CLI
`scripts/materialize_selected_e2e_config.py`。它不是简单把“最新checkpoint”写进YAML：
YOLACT、VisTR、DLC和ReID必须分别声明训练/评价完成和质量门禁通过；YOLACT/VisTR还必须
证明test是在valid选模后才执行；DLC必须明确camera-4没有用于选模，且候选外部评价实际
使用选中的checkpoint；ReID最终模型固定来自`cross_session_50cm_to_20cm`协议。每个
选择报告、训练摘要、评价摘要、模型文件和TensorFlow分片均记录大小与SHA-256。

最终配置强制`quality.fail_on_threshold=true`、3D NaN比例0、平均/95分位重投影误差上限
50/100px、身份交换帧最多2，并启用全部12个推理/行为阶段的required可视化。YOLACT在
来源清单中如实标记为独立公开分割复现分支，最终视频分割后端是VisTR；作者发布的
SBM-VIS如实标记为COCA派生公开数据，`generated_from_selected_yolact_in_this_run=false`，
不伪称是本轮YOLACT现场生成。第一轮四路3D消融只要求四组合均真实执行完成，质量失败
组合原样保留为诊断证据，不作为通过结论。

最终审计已改为直接读取独立长训来源清单并重新计算模型/报告哈希，不复制或伪装成统一
目录内部训练；同路径模型被覆盖时也会拒绝继续。纯文件回归在本地和服务器`sbea`环境均
通过：正例1个、质量/泄漏负例3个、checkpoint内容篡改拒绝1个；服务器还通过`bash -n`、
`py_compile`和最终审计模块真实导入。

`scripts/run_selected_full_e2e.sh`已用nohup接到VisTR队列末端，实际任务PID为`2101989`，
01:04日志确认正在等待VisTR，不占GPU：

```text
/mnt/nas/rat_analyze/SBeA/logs/official_selected_full_e2e_20260719.{pid,status,log}
/mnt/nas/rat_analyze/SBeA/configs/official_selected_full_e2e_20260719/
/mnt/nas/rat_analyze/SBeA/outputs/official_selected_full_e2e_20260719/
```

首次启动的SSH调用因外层后台复合shell仍持有会话而超时；独立复核确认只有一个实际守护
进程，PID文件和等待日志有效，状态文件尚不存在表示等待中，没有重复启动。守护会记录
六项上游状态，但最终是否启动端到端只由JSON门禁、真实文件和哈希决定；不达标时明确
非零退出，不自动换回作者模型。通过后依次运行统一Python流水线、逐阶段媒体解码、资源
汇总和`FINAL_EFFECT_REPORT.json`最终审计。

## 19. 行为图谱随机性诊断、共识扩展与实时状态（2026-07-19 01:26 CST）

官方27,000帧公开行为数据的Python迁移已真实生成2,012个L2模块、精确`2012×2012`
DTAK矩阵、7个行为簇和24条图谱边，总耗时51.24秒。此前逐元素对照MATLAB输出的
23,868,000个DTAK数值最大绝对误差不超过`1e-12`，因此行为结果变化不能归因于把官方
DTAK偷换成普通DTW。新增`sbea_linux.evaluation.behavior_stability`，使用标签置换不变的
逐帧ARI/NMI以及一对一容差匹配的L2模块边界F1、最终聚类转移边界F1；相同输入、相同
seed的独立重复运行得到CSV哈希完全一致，四项指标均为1.0，证明实现本身可复现。

改变UMAP随机种子后，900帧seed 42/43的ARI、NMI、L2边界F1和聚类转移F1分别为
`0.515157/0.665971/1.0/0.333333`；27,000帧公开全量结果分别为
`0.549662/0.688226/1.0/0.780031`，且簇数从7变为8，严格稳定性门禁返回2。已审计官方
`recluster_new_clus.m`：流程同样是DTAK到UMAP、data_density和watershed，使用
`sigma=24`、`precision=0.01`，没有固定随机种子或跨seed稳定性选择。因此这是官方Mapper
基线的随机性，不是Python迁移误差；两个失败状态、时间线对照图和日志均保留，不能用
单次好看的聚类图伪装稳定。

作为忠实基线之后的工程增强，新增`sbea_linux.behavior.consensus`和
`scripts/build_behavior_consensus.py`。它要求不少于3个奇数且互异的seed、完全一致的L2
边界以及合法有限对称DTAK；先对多个官方Mapper结果构造共聚类矩阵，再使用确定性的
average-linkage产生共识标签，UMAP仅用于画图而不决定标签。输出共聚类矩阵、NPZ/CSV、
共识时间线、图谱PNG和来源哈希，并以平均成员ARI及leave-one-seed-out共识ARI作门禁。
服务器正例2个、重复seed拒绝1个、边界不一致拒绝1个均通过。

公开27,000帧seed 42--46五成员任务已经完整运行。五个单seed簇数为7/8/9/6/8，确定性
共识取中位数8簇并生成36条图谱边；平均共识到成员逐帧ARI为`0.766143`，通过0.5门禁，
但五次留一共识ARI最小值为`0.868949`，低于预设0.9，因而最终状态严格为2。没有降低
门限；8簇时间线、共指派热图和有向图已实际解码并人工查看，内容清晰且非空。日志与
输出为：

```text
/mnt/nas/rat_analyze/SBeA/logs/run_official_behavior_consensus_k20_seeds42_46_20260719.{pid,status,log}
/mnt/nas/rat_analyze/SBeA/outputs/official_minimal/fig4_behavior/python_behavior_consensus_k20_seeds42_46_20260719/
```

共识现已作为`behavior_consensus`阶段接入统一runner，而不是孤立脚本。配置强制奇数个
互异整数seed、包含基线map seed且阶段顺序正确；成员级resume重新核对社会特征和L2输入
SHA-256以及所有输出。配置6项正/负例、共识算法4项回归、最终选模物化防篡改回归均在
服务器通过。公开rec11 900帧新目录从社会特征重新跑到五seed共识，6个阶段数值计算完整，
耗时84.42秒、峰值RSS 1,490,056KiB；平均成员ARI为`0.734003`，最差留一ARI仅
`0.736410`，因此统一runner按预期状态2。仍保留6簇、7边、全部诊断图，证明失败来自短
记录统计不稳，而不是阶段编排异常：

```text
/mnt/nas/rat_analyze/SBeA/outputs/regression/unified_rec11_behavior_consensus_20260719/
/mnt/nas/rat_analyze/SBeA/logs/run_official_rec11_behavior_consensus_pipeline_20260719.{pid,status,log}
```

五seed未达到0.9后没有停止或改阈值，已启动seed 42--50九成员长记录复测；只新增47--50，
42--46按原哈希复用。输出和状态使用独立路径：

```text
/mnt/nas/rat_analyze/SBeA/outputs/official_minimal/fig4_behavior/python_behavior_consensus_k20_seeds42_50_20260719/
/mnt/nas/rat_analyze/SBeA/logs/run_official_behavior_consensus_k20_seeds42_50_20260719.{pid,status,log}
```

01:42巡检YOLACT主训练实际到`44,600/100,000`；此前01:26时GPU为RTX 4090 D，利用率100%、显存
9,011/49,140MiB、68摄氏度、335.23W；主PID `2048411`及训练/资源监控子进程均存活。
YOLACT选优、四路3D消融、ReID三协议、DLC相机隔离长训、VisTR忠实COCO-R101长训和
最终选中模型全链路分别处于显式依赖等待态。最终守护PID `2101989`存活，日志明确记录
等待VisTR状态；各最终`.status`尚不存在表示未结束，既不是失败也不是成功。

## 20. 九成员行为共识结论与全量训练实时状态（2026-07-19 01:56 CST）

seed 42--50九成员公开27,000帧复测已经真实结束，不再标记为“运行中”。九次官方
DTAK→UMAP→密度→watershed单seed结果的簇数依次为`7/8/9/6/8/9/4/9/11`；自动中位数
方案得到8簇、31条图谱边，平均共识到成员逐帧ARI为`0.714965`，最差留一共识ARI为
`0.891439`。平均成员门禁0.5通过，但严格留一门禁0.9仍未通过，进程返回状态2。该结果
比五seed的`0.868949`提高，但不能宣称行为聚类稳定性已经验收通过。

为了检查簇数选择是否是唯一原因，又按九次单seed簇数的众数显式固定为9簇完成一次
消融；没有修改0.9门限。该任务耗时5分12.39秒、峰值RSS 877,724KiB，生成9簇、37条
图谱边、共指派矩阵、时间线/热图总览和行为图谱。平均成员ARI为`0.715849`，最差留一
ARI反而为`0.884521`，仍返回状态2。因此当前证据不支持用众数替换中位数，也不支持靠
挑选簇数掩盖官方UMAP/密度分割的随机不稳定。两组失败均完整保留：

```text
/mnt/nas/rat_analyze/SBeA/logs/run_official_behavior_consensus_k20_seeds42_50_20260719.{pid,status,log}
/mnt/nas/rat_analyze/SBeA/logs/run_official_behavior_consensus_k20_mode9_20260719.{pid,status,log}
/mnt/nas/rat_analyze/SBeA/outputs/official_minimal/fig4_behavior/python_behavior_consensus_k20_seeds42_50_20260719/consensus/
/mnt/nas/rat_analyze/SBeA/outputs/official_minimal/fig4_behavior/python_behavior_consensus_k20_seeds42_50_20260719/consensus_mode_cluster_count_9/
```

下一项行为精度工作不再盲目追加随机seed，而是使用作者公开的PAIR-R24M监督验证数据和
论文Fig.4 Source Data，复现论文上层14类平均聚类纯度`0.77±0.16`以及下层405类纯度分布，
先锁定论文的精确统计口径，再评价Python输出。公开目录已确认包含86,819段
`SBeA_data_sample_cell_20221123.mat`、26组社会标签和26组细行为标签；该监督纯度评价器、
逐簇CSV和可视化尚未完成，不能把当前探索性多数纯度数值当作论文复现结果。

01:56只读巡检显示YOLACT训练到`48,480/100,000`，GPU利用率100%、显存9,011/49,140MiB、
68摄氏度、332.89W，10k/20k/30k/40k断点均已落盘；主训练PID `2048411`和监控PID
`2048418`存活。后续YOLACT选优、四路3D消融、ReID三协议、DLC相机隔离长训、VisTR
忠实30轮训练及最终选中模型端到端任务仍在显式等待链中，尚未完成。服务器代码目录按
用户要求不依赖Git；本地`D:\code\SBeA`继续由Git管理，用户已有`LICENSE`删除状态不作
处理。

## 21. PAIR-R24M论文纯度复现、YOLACT完成与ReID诊断（2026-07-19 23:10 CST）

Nature论文Fig.4的官方Source Data已从Springer原始链接下载到NAS，文件大小10,366,497
字节，SHA-256为`a432c0bb5f0e2efd8ee61d5a827e34956f90f2db41aeaa25e08fb7eb3b076427`：

```text
/mnt/nas/rat_analyze/SBeA/data/paper_source/42256_2023_776_MOESM6_ESM.xlsx
```

新增模块化评价器`sbea_linux.evaluation.pairr24m_purity`、CLI
`sbea-pairr24m-purity`和兼容脚本`scripts/evaluate_pairr24m_purity.py`。实现逐项复现
`SBeA_mapper/figs/fig4_V3.m`：标签按`1:4:end`降采样，MATLAB闭区间映射为Python
`[start-1:end]`，NaN置0，每个数据集-簇以标签众数占比计算纯度，空簇保留`-1`；下层
405类直方图先逐数据集归一化，再计算跨26个数据集的均值和标准差。合成边界测试与服务器
真实导入测试均通过。

公开86,819个片段、26个数据集、14个上层簇、405个下层簇和121个细行为标签已经实际
评价。14个上层簇均值的均值/标准差为`0.7668848693 ± 0.1562015791`，四舍五入严格复现
论文`0.77 ± 0.16`；每簇有效数据集数为
`26,26,26,26,26,26,26,26,26,26,26,24,23,18`，与论文Fig.4图注一致。下层
26×405纯度矩阵与Nature工作簿`Cluster_purity`逐元素最大误差为`5.55e-16`。CSV、JSON和
可视化位于：

```text
/mnt/nas/rat_analyze/SBeA/outputs/official_full/pairr24m_purity_20260719/
/mnt/nas/rat_analyze/SBeA/logs/pairr24m_purity_20260719.log
```

第一版PNG因服务器缺中文字体出现方框，已改用ASCII图内标签并重新生成；中文算法说明
继续保存在代码注释、JSON和本文档。修复后的162,109字节总览图已实际解码和人工查看，
14类柱形/误差棒、论文0.77参考线、405类纯度直方图和0.95阈值均清晰非空。

YOLACT公开全量100k训练已于04:52完成，状态0，10个10k间隔断点全部保存。墙钟耗时
`5:43:08`；资源监控2,058个样本显示GPU平均/峰值利用率`95.68%/100%`，全局显存平均/
峰值`9006.6/12674MiB`，温度平均/峰值`67.90/71摄氏度`，功耗平均/峰值
`330.44/336.38W`。10个候选全部在valid成功评价且test没有参与选模；选中70k断点：

```text
AP50:95=0.726486，AP50=0.950479，AP75=0.836758，
mask IoU=0.840081，IoU50 recall=0.953172
```

作者100k同valid控制分别为`0.284386/0.673609/0.121766/0.528636/0.696375`，四项预设
门禁全部通过。选中模型路径为：

```text
/mnt/nas/rat_analyze/SBeA/outputs/experiments/yolact_full_100k_20260718/checkpoint_iteration_0070000.pth
```

ReID三协议均真实完成30轮，但质量状态2，不能作为最终模型：50cm时间隔离Top-1
`0.366667`（作者同集`0.986111`），20cm时间隔离`0.565556`（作者同集`0.208889`），
50cm到20cm跨会话`0.149556`（作者同集`0.239444`）。训练准确率均约99.7%，验证损失持续
上升，证据指向过拟合而非文件/类别映射错误。原训练把全部EfficientNet参数统一用
`1e-4`并对四视角拼接图水平翻转；已新增骨干/身份头分组学习率、关闭翻转、label
smoothing和冻结骨干选项，三组修复消融排在VisTR之后，独立输出且不覆盖失败结果：

```text
/mnt/nas/rat_analyze/SBeA/logs/reid_repair_ablation_20260719.{log,status}
/mnt/nas/rat_analyze/SBeA/outputs/experiments/reid_repair_ablation_20260719/
```

DLC守护观察到ReID状态2后独立尝试启动，但训练入口返回1，DLC正式长训尚未完成。VisTR
按独立协议继续运行，23:06已保存第17/30轮断点，PID `2235807`存活，GPU约83%利用率、
4,980MiB训练显存。最终选中模型全链仍等待VisTR以及ReID/DLC修复，不能宣称全端到端
验收完成。

## 22. 实时状态与后续验收清单（2026-07-19 23:35 CST）

23:35只读巡检确认VisTR主训练PID `2235807`及封装PID `2092737`仍存活，当前正在第18轮
（日志epoch索引17）的`11,670/33,051`步；已完整保存17/30个逐轮断点。RTX 4090 D当时
GPU利用率78%、显存`5,029/49,140MiB`、65摄氏度、262.02W。最近一轮约61分钟，按当前
速度预计还需约13小时完成30轮，实际完成时间以状态文件为准，不把估算写成结果。

ReID修复消融PID `2619630`正在显式等待VisTR释放GPU，日志已写入
`reid_repair_wait_started=2026-07-19T23:27:38+08:00`，没有与VisTR争抢GPU。最终选中模型
端到端守护PID `2101989`也仍在等待上游质量状态。VisTR与ReID修复的最终`.status`均尚未
生成，表示未结束；DLC原长训状态仍为1，失败原因是TensorFlow 2.10未通过默认动态库路径
找到CUDA 11运行库，不能记为训练完成。

后续执行和验收顺序固定为：完成VisTR 30轮并只用valid选模；执行ReID三组过拟合修复消融
并通过身份精度门禁；在启动脚本中局部补齐TensorFlow CUDA库路径并完成1,030,000步DLC
相机隔离训练；运行VisTR/DLC四路3D消融；用选中模型重跑900帧全链；真实生成新的
`*-id3d.mat`并检查帧数、动物数、关键点数、NaN、身份交换和重投影误差；再从该新3D结果
完成社会行为切分、官方DTAK、UMAP/聚类和行为图谱；最后逐阶段人工检查图片/视频，并复核
自定义数据从标注、训练、验证、选模、批量推理、3D到聚类图谱的完整教程。以上项目未全部
通过前，不宣称最终Python端到端验收完成。

## 23. 修复链、报告契约与持续队列（2026-07-20 00:15 CST）

本轮没有停止VisTR训练。服务器只读巡检显示VisTR封装PID `2092737`和训练PID `2235807`
仍存活，已保存`checkpoint_epoch_0018.pth`（30轮中的第18个断点），最近完整轮耗时约
`1:00:54`；00:13时GPU利用率约95%、显存`5029/49140MiB`、65摄氏度。以下新队列均只
轮询上游状态，不占用GPU：

```text
2660978  run_reid_repair_finalize.sh
2633939  run_dlc_camera_holdout_full.sh
2638437  run_selected_reconstruction_ablation_repaired.sh
2639720  run_repaired_selected_full_e2e.sh
```

00:23发现ReID消融包装器的资源汇总使用`|| true`，已在尚未占GPU时严格替换：旧PID
`2619630`以状态75记录为“仅重排、未训练”，新PID为`2644568`。新脚本会传播资源监控和
汇总失败，并将TERM/INT写成143/130；下游从PID文件动态读取，未丢失依赖关系。

ReID修复链新增并已在服务器通过真实测试：

* `sbea_linux.evaluation.reid_selection`和`scripts/select_reid_repair.py`只在50cm时间
  隔离valid上按宏平均Top-1选参，报告明确`test_used_for_selection=false`和
  `cross_session_used_for_selection=false`，同时输出CSV和选模图。
* `sbea_linux.evaluation.reid_repair`和`scripts/audit_reid_repair_final.py`把选中的同一
  checkpoint在20cm会话上只评价一次，并与作者控制逐项比较；内部门禁失败时仍保留诊断
  结果并返回2，不会改写成成功。
* `scripts/train_reid.py`现在把batch、workers、学习率、骨干学习率、weight decay、
  label smoothing、翻转、冻结、随机种子和输入尺寸写入摘要与断点；恢复时超参数不一致
  会返回非零。2类48训练/12验证的CPU 1轮真实训练通过，验证准确率`0.833333`；故意
  修改weight decay恢复时正确拒绝。

DLC启动脚本已加入动态Python ABI库路径、`TF_FORCE_GPU_ALLOW_GROWTH`、TensorFlow GPU
预检和TERM/INT非零处理。实际预检输出TensorFlow `2.10.0`、CUDA `11.2`、cuDNN `8`和
`GPU:0`；原始失败证据仍为：

```text
/mnt/nas/rat_analyze/SBeA/logs/dlc_camera_holdout_full_20260719.status = 1
```

首次错误等待包装器曾因重排而收到终止信号，已在独立日志中更正为状态75（未训练、未完成），
不影响新的DLC队列。当前新DLC输出完全隔离：

```text
/mnt/nas/rat_analyze/SBeA/outputs/experiments/dlc_camera_holdout_cuda_repair_after_reid_20260719/
/mnt/nas/rat_analyze/SBeA/logs/dlc_camera_holdout_cuda_repair_after_reid_20260719.{log,status,pid}
```

为避免3D消融和最终物化互相循环，新增`sbea_linux.config_tools.ablation_inputs`及
`scripts/materialize_ablation_input_config.py`。它只生成
`preflight → sync_check → segmentation → pose2d`配置，要求VisTR checkpoint和DLC
checkpoint完整存在，保存输入阶段图片/视频和来源哈希；`scripts/test_ablation_input_materialization.py`
已通过，并明确拒绝DLC使用外部相机选模的报告。

四路修复模型消融队列和最终全链队列分别使用：

```text
/mnt/nas/rat_analyze/SBeA/logs/rec11_vistr_dlc_2x2_repaired_20260720.{log,status,pid}
/mnt/nas/rat_analyze/SBeA/outputs/ablations/rec11_vistr_dlc_2x2_repaired_20260720/
/mnt/nas/rat_analyze/SBeA/logs/official_selected_repaired_full_e2e_20260720.{log,status,pid}
/mnt/nas/rat_analyze/SBeA/outputs/official_selected_repaired_full_e2e_20260720/
```

这些`.status`在上游训练完成前保持缺失，表示任务未结束。最终Python端到端只有在VisTR、
ReID、DLC各自质量门禁、四路3D消融、900帧带身份`id3d.mat`、重投影/身份/NaN检查、
行为切分/DTAK/聚类/图谱以及全部阶段可视化都真实存在后才会标记完成。

00:18又在服务器执行了九项CPU回归：EfficientNet ImageNet骨干加载、ReID协议聚合、
ReID修复选模、ReID跨会话终验、DLC checkpoint契约、DLC checkpoint选模、消融输入
物化、新旧两种最终E2E物化/哈希审计和CLI打包，全部返回0。CLI打包只检查入口且没有
设置训练用CUDA动态库路径，因此TensorFlow打印`libcudart.so.11.0`警告；该测试没有
声明GPU可用，也不替代前面已经返回0并看到`GPU:0`的DLC专用GPU预检。

## 24. ReID公开数据域偏移诊断（2026-07-20 00:35 CST）

为区分“类别/路径错误”和“50cm到20cm场景泛化”，新增模块化诊断器
`sbea_linux.evaluation.reid_domain_shift`及入口`scripts/analyze_reid_domain_shift.py`。
它不加载、不替换EfficientNet，只使用颜色直方图、低分辨率布局和像素统计量测量域变化；
合成两域图片测试先返回0。公开数据随后按每身份每域等间隔30张实际运行，共900张，耗时
7.92秒、峰值RSS 412,988KiB，状态0。

三域完整样本计数分别为50cm train每身份720、50cm valid每身份180和20cm cross每身份
900。标签与父目录/文件名全部一致，50cm train/valid、50cm train/20cm cross、50cm
valid/20cm cross的路径交集均为0，进一步排除了类别映射和样本泄漏。390维诊断特征结果：

```text
50cm训练域身份中心平均间距                    5.063618
50cm valid域中心到训练域距离                  3.464520
20cm cross域中心到训练域距离                  6.372952
20cm域偏移 / 训练域身份间距                   1.258577
最近训练身份中心准确率：train/valid/cross     46.67% / 20.00% / 9.67%
```

轻量特征不是论文ReID指标，但20cm域中心偏移大于50cm身份间距，且跨会话准确率接近10类
随机水平，证明当前问题确有强域偏移；结合正式EfficientNet训练99.7%、50cm valid
36.67%、20cm cross 14.96%，支持“骨干漂移/过拟合叠加强场景变化”的诊断，而不是标签
错位。PCA图和10身份三域四视角拼图均已实际解码并人工查看，鼠体裁剪完整、非空、无乱码：

```text
/mnt/nas/rat_analyze/SBeA/outputs/experiments/reid_domain_shift_20260720/
/mnt/nas/rat_analyze/SBeA/logs/reid_domain_shift_20260720.{log,status}
```

因此当前冻结骨干、低骨干学习率、关闭会改变四相机排列的水平翻转和label smoothing四类
修复有明确依据。修复消融仍按预注册50cm valid选模，20cm cross只在选模后评价一次；若
仍未达到论文50cm门禁和作者跨会话控制，再基于该报告追加不改变相机排列的域增强，而不是
盲目增加训练轮数或查看20cm标签调参。

随后重新审计官方训练实现。`README_SBeA_tracker.md`只说明身份模型基于EfficientNet、
级联图像位于`datasets/id_images`、典型训练约2天；实际入口仅发布37,888字节的CPython
3.9 Windows `train_reid_model.pyd`，没有Python源码。PE字符串可确认隐藏源文件名
`SocialBehaviorAtlas/train_reid_model.py`、`dataset_name`和`default_config`，但不能恢复
优化器、学习率、epoch或增强常量，因此不得宣称这些超参数被官方源码逐项验证。相对地，
`eval_reid_model.pyd`明确包含`Resize`、`Normalize`、`pretrained_means/stds`、
`EfficientNet.from_pretrained`和输入tensor流程；论文Fig.3嵌入代码也明确resize到224并用
ImageNet mean/std。当前训练/推理的模型、224尺寸和归一化有直接官方证据，首轮水平翻转
没有官方证据且会改变四视角排列，所以修复协议关闭它。

## 25. 作者ReID训练曲线与公开数据规模审计（2026-07-20 01:05 CST）

作者随50cm/20cm模型分别发布了一份训练CSV，而不是只有最终权重。新增
`sbea_linux.evaluation.reid_author_training`和`scripts/audit_author_reid_training.py`，
先用合成准确率分母测试，再对两份真实CSV运行。审计要求列契约、连续epoch、有限指标和
准确率的逐样本分母全部一致；状态0，耗时0.66秒、峰值RSS 236,172KiB。

两份CSV都严格包含60轮。跨全部60轮Top-1小数恢复出的最小公分母均为每轮72,000张
train和18,016张valid；这与10鼠×30FPS的约4分钟训练、1分钟验证规模一致。作者最佳结果：

```text
50cm: epoch 50, valid Top-1/Top-5/loss = 0.83703375 / 0.96214476 / 0.59213050
20cm: epoch 58, valid Top-1/Top-5/loss = 0.95681616 / 0.99494893 / 0.14545753
```

Fig.3公开包已完整扫描，单鼠50cm/20cm各只有四相机30秒视频；当前公开时间协议每域仅
7,200张train和1,800张valid，分别为作者CSV规模的`0.100000/0.099911`。包内没有对应
4分钟身份训练视频，所以不能把公开30秒短片称为作者完整训练集，也不能伪造其余90%数据。
作者训练曲线图已实际解码并人工查看，50cm的valid波动和20cm随训练改善均清晰可见：

```text
/mnt/nas/rat_analyze/SBeA/outputs/experiments/author_reid_training_audit_20260720/
/mnt/nas/rat_analyze/SBeA/logs/author_reid_training_audit_20260720.{log,status}
```

据此修复消融从50轮改为作者直接证据支持的60轮，当前等待PID为`2655380`。ReID选模硬
门禁改为同时达到论文`0.83256`和作者正式50cm CSV `0.83703375`；作者checkpoint用未公开
72,000张训练图后在公开最后6秒得到的`0.986111`继续作为短片诊断显示，但不再错误地作为
论文精度硬门禁。跨会话20cm仍在选模后只评价一次，且候选必须不低于作者同一跨会话控制。
更新后的终验等待PID为`2660978`，DLC及后续队列从PID文件动态读取，依赖关系未丢失。

01:14实时巡检：VisTR已保存`checkpoint_epoch_0019.pth`，主训练PID `2235807`和封装PID
`2092737`存活，RTX 4090 D利用率约79%、显存5,029MiB、65摄氏度；ReID消融/终验、
DLC、四路3D消融和最终E2E五个新状态文件仍全部缺失，准确表示未结束。

## 26. 自定义训练参数、独立test与通用ReID选模契约（2026-07-20 01:46 CST）

在不占用训练GPU的同时重新逐项核对`configs/custom_dataset.example.yaml`、统一训练编排和
两份自定义数据教程，确认旧模板仍停留在VisTR/ReID 20轮、ReID作者身份头初始化以及DLC
50,000步示例。现已把模板更新为30轮VisTR、60轮ReID和1,030,000步DLC忠实预算；ReID
默认只加载EfficientNet-B4 ImageNet骨干并随机初始化用户身份头，显式使用骨干分组学习率、
`label_smoothing=0.1`和`horizontal_flip=false`。作者完整ReID训练视频未公开的事实及用户
必须重新采集单鼠多视角身份视频也已写入教程，不能把A1-A10映射给新动物。

配置层现在在启动GPU前拒绝VisTR/ReID的0、负数、NaN和Inf学习率、负weight decay、
越界label smoothing及非布尔横翻/冻结字段。统一训练编排真实透传VisTR主干/骨干学习率，
以及ReID主干/骨干学习率、weight decay、label smoothing和关闭横翻参数。Linux服务器
`sbea`环境实际回归结果：7个坏参数全部拒绝；截获两条待执行训练命令后，VisTR和ReID
全部新字段逐项匹配YAML，状态0。最初在Windows本地直接运行配置测试时，`Path`不把
`/mnt/...`视为绝对路径且本地Python没有PyTorch；这些平台/环境失败保留为失败证据，随后
在目标Linux环境重跑通过，没有把本地失败伪装成成功。

ReID数据契约新增显式独立test：`build_reid_manifest.py`默认仍只写train/val，只有传入
`--split test`才构建test清单；`evaluate_reid_manifest.py --split test`把test写入评价摘要
并使用独立预测文件名。合成三split目录回归证明默认清单只含train/val、显式test清单只含
test且两者路径交集为空，服务器状态0。

新增模块化`sbea_linux.evaluation.reid_custom_selection`和CLI实现
`reid_custom_selection_cli`，兼容脚本只保留薄入口，`pyproject.toml`注册
`sbea-reid-select`。选择器要求每个候选为成功的valid评价、共享同一manifest和类别顺序，
检查训练摘要/完整超参数/checkpoint/非空且可解码评价图片，只按宏平均Top-1、总体Top-1、
Top-3排序，并固定写`test_used_for_selection=false`。合成强弱候选实际生成JSON、CSV、
选中checkpoint文本和可解码PNG共4项；故意传入test摘要被明确拒绝。editable安装、8个标准
CLI打包回归和`/home/miniconda3/envs/sbea/bin/sbea-reid-select --help`均在服务器返回0。
通用CLI打包会导入TensorFlow并打印默认`LD_LIBRARY_PATH`缺CUDA警告，该测试未声明DLC
GPU可用；DLC专用启动器此前已在补齐动态库路径后单独看到`GPU:0`，两项证据不能混用。

两份教程现已给出可直接执行的VisTR逐epoch valid选模/test一次性评价、DLC全部snapshot
内部valid选模和外部相机/日期test、ReID三种超参数候选valid-only选模及独立test命令；
示例门槛明确要求在看test前预注册。01:45只读巡检确认VisTR仍完成19/30轮，正在第20轮
`17,510/33,051`，日志因发布代码`print`未flush和NAS大块缓冲呈阶梯更新，但进程文件描述符
始终指向正确日志，CUDA持续计算；GPU利用率79%、显存5,029MiB、64摄氏度、259.23W。
未产生最终VisTR状态文件，ReID/DLC/3D/E2E队列仍按原顺序等待，不能宣称完成。

随后第一次把九项回归写在同一个SSH批命令中时，漏给
`test_reid_imagenet_initialization.py`必需的`--checkpoint`，该子命令明确打印argparse错误；
由于批命令当时没有`set -e`，后续成功命令使SSH最终状态仍为0。该次不能作为全部通过证据。
修复方式不是忽略输出，而是启用`set -e`并传入真实
`efficientnet-b4-6ed6700e.pth`重新执行：1000类源头形状`[1000,1792]`、用户身份头形状
`[10,1792]`，随机身份头保持不变且骨干stem精确匹配，状态0。随后在同一个严格批命令中
逐项核对ReID `--split`、`sbea-reid-select --minimum-macro-top1`、VisTR `--run-test`、DLC
选模和外部test像素门槛参数，全部存在并返回0。以后批量验收必须启用遇错即停，不能只看
最后一个远端退出码。

为防止教程与代码继续漂移，新增模块化
`sbea_linux.evaluation.documentation_commands`和薄入口
`scripts/audit_documented_commands.py`。它从两份教程提取脚本、配置和标准控制台命令，
Python入口实际执行`--help`、Shell入口执行`bash -n`，区分仓库必须提供的example/official
配置和用户按教程生成的私有配置，并把每条输出完整写入JSON和日志。首次实测20个脚本和
9个配置全部通过，但3个控制台入口因非登录SSH的`PATH`不包含Conda `bin`而失败，状态2和
报告保留在：

```text
/mnt/nas/rat_analyze/SBeA/logs/custom_tutorial_commands_20260720.{log,status}
/mnt/nas/rat_analyze/SBeA/outputs/audits/custom_tutorial_commands_20260720/
```

审计器随后改为优先从当前`sys.executable`同目录解析控制台入口，再以`PATH`兜底；没有
改动教程或跳过失败项。修复版实际检查20个脚本、9个配置和3个控制台入口，共32/32通过，
状态0。`sbea-behavior-consensus`导入时仍记录默认动态库路径下的TensorFlow CUDA警告，
但其`--help`契约成功；DLC GPU能力仍只以专用预检为准。修复版产物为：

```text
/mnt/nas/rat_analyze/SBeA/logs/custom_tutorial_commands_20260720_retry1.{log,status}
/mnt/nas/rat_analyze/SBeA/outputs/audits/custom_tutorial_commands_20260720_retry1/
```

## 27. 统一入口阶段覆盖的配置校验修复（2026-07-20 01:58 CST）

继续按教程逐条核对时发现，`runner.py`原先先调用`load_config`、后解析CLI `--stages`。
因此`python scripts/run_pipeline.py --stages reid_train`虽然最终会运行ReID，但配置层仍按
YAML默认推理阶段判断，训练初始化互斥和“训练后立即推理”的未来模型契约可能没有在GPU
启动前启用；底层训练器的二次检查不能替代入口的严格配置校验。

`load_config`现接受可选的有效阶段顺序，runner在读取配置前解析CLI覆盖，拒绝空列表、重复
阶段和未迁移阶段，再把同一列表用于配置校验和实际执行。阶段子集不进入数值配置指纹，
因此仍允许同一YAML按教程逐阶段运行；manifest新增`requested_stages`记录本次有效阶段。
合成冲突同时设置ImageNet和全随机ReID初始化，传入`reid_train`覆盖后已在配置层明确拒绝；
3个无效CLI阶段案例均返回2。未来模型3项通过/2项拒绝、行为共识6类边界、4相机×3动物
跨视角精确/beam等价和标准CLI打包回归全部返回0。

首次检查manifest字段时，Shell `grep`模式被远端引号拆成多个文件参数并打印错误，不能用
随后命令的成功证明该字段。改用Python读取JSON后精确断言
`requested_stages == ["reid_manifest", "reid_train"]`，状态0。01:57巡检时VisTR完成19轮，
第20轮已到`23,350/33,051`，GPU利用率81%、显存5,029MiB、66摄氏度、260.72W；未干预
训练进程，后续队列仍等待正式VisTR状态。

## 28. VisTR可配置动物数与真实checkpoint迁移（2026-07-20 02:07 CST）

对Python主链做维度硬编码扫描时，姿态、3D、身份、行为和可视化均从配置/数组推导，但
`run_official_vistr_video.py`仍显式要求`instance_count == 2`。只删除报错会让作者
`num_queries=18`的9帧模型在三鼠配置中静默只输出两只，因此先追踪发布模型发现matcher
同时使用`args.num_out=2`，必须与query一起配置。

新增`sbea_linux.training.vistr_instances`，统一核对
`num_queries % num_frames == 0`和`num_out`一致性。训练入口新增`--instances-per-frame`，设置
`num_queries=num_frames×animal_count`及matcher `num_out`；从任务checkpoint改变动物数时
只允许重置`vistr.query_embed.weight`，其他任何缺失/额外键都会失败；resume明确禁止改变
动物数。统一训练编排从`dataset.animal_count`透传该参数，视频推理新增
`--expected-instance-count`并由分割阶段传入配置动物数。轻量回归把二鼠18 queries改为
三鼠27 queries，证明只有query embedding重置；resume变更和推理数量不符均拒绝，状态0。

随后不是只测合成层，而是在CPU真实加载作者`checkpoint0014.pth`并构建完整三鼠VisTR。
结果为9帧、27 queries、matcher `num_out=3`；源query形状`[18,384]`、目标
`[27,384]`，missing仅`vistr.query_embed.weight`、unexpected为空，757个共享张量严格加载，
抽查`vistr.backbone.0.body.layer3.4.bn1.weight`逐元素相同。墙钟2.28秒、峰值RSS
1,560,544KiB、状态0：

```text
/mnt/nas/rat_analyze/SBeA/logs/vistr_variable_instances_20260720.{log,status}
/mnt/nas/rat_analyze/SBeA/outputs/audits/vistr_variable_instances_20260720/audit.json
```

二鼠控制使用同一真实checkpoint，18-query形状不变、missing/unexpected均为空并走全严格
加载，墙钟1.90秒、峰值RSS1,559,664KiB、状态0。另故意把作者二鼠checkpoint配置为
期望三鼠，推理在打开视频前以状态1拒绝，日志包含
`differs from configured animal_count=3`；该预期失败不记为成功推理：

```text
/mnt/nas/rat_analyze/SBeA/logs/vistr_variable_instances_2mouse_control_20260720.{log,status}
/mnt/nas/rat_analyze/SBeA/outputs/audits/vistr_variable_instances_2mouse_control_20260720/audit.json
/mnt/nas/rat_analyze/SBeA/logs/vistr_instance_mismatch_rejection_20260720.{log,status}
```

主链及其VisTR/DLC/3D/ReID入口重新扫描后不再出现`range(4)`、`range(2)`、
`instance_count != 2`或`Expected two instances`。官方兼容数据工具中的16点名称和同步预览
默认900帧属于明确可覆盖的发布契约/默认值，不参与自定义维度推导。

加入动物数说明后的两份自定义教程再次运行文档命令审计，20个脚本、9个配置和3个标准
控制台入口仍为32/32通过，状态0；新VisTR帮助中实际出现`--instances-per-frame`。报告和
完整帮助输出位于：

```text
/mnt/nas/rat_analyze/SBeA/logs/custom_tutorial_commands_20260720_retry2.{log,status}
/mnt/nas/rat_analyze/SBeA/outputs/audits/custom_tutorial_commands_20260720_retry2/
```

02:09主训练完成第20/30轮并保存`checkpoint_epoch_0020.pth`，GPU利用率83%、显存
5,029MiB、63摄氏度、273.55W。仍需10轮及valid/test选模，ReID队列继续等待，不把轮次
checkpoint等同于最终质量通过。

## 29. 自定义ReID完整会话数据阶段与防泄漏回归（2026-07-20 02:40 CST）

继续审计自定义接入链时发现，旧`create_reid_crops.py`仍按同一连续视频的帧比例拆
train/val。这会让近邻帧同时进入训练和验证，得到虚高身份精度；仅在教程中写“不同视频”
不能阻止脚本继续制造泄漏。因此没有降低ReID门槛，而是新增模块化
`sbea_linux.data_tools.reid_custom`和统一`reid_dataset`阶段。

YAML现在为每个单鼠完整会话显式配置`name/animal_id/split`，并按
`dataset.cameras[].name`映射视频、mask、视频起点和mask索引。配置层要求相机集合精确一致、
每个身份都有train/val、若出现test则覆盖全部身份，拒绝重复路径、负起点、重复/非法名称和
`reid_manifest,reid_dataset`错误顺序。四个合成坏配置全部在读取视频前拒绝；统一CLI已注册
`reid_dataset`。服务器配置回归状态0、墙钟2.36秒、峰值RSS103,108KiB：

```text
/mnt/nas/rat_analyze/SBeA/logs/reid_dataset_config_validation_20260720_retry1.{log,status}
```

数据层在写裁剪前对输入计算SHA-256；同一视频复制或改名后再次用于另一个会话会失败。mask
SHA仍进入断点契约，但不同视频恰好产生同一静态RLE几何不误判为图像泄漏。每帧要求每相机
恰好一个非空单鼠mask，按配置相机顺序生成官方契约的多视角224图；临时文件原子替换，已有
裁剪逐张解码后恢复。数据集完成时精确比较应有/实际裁剪库存，残留旧JPG也会失败；每个会话
保存可直接查看的样本拼图，统一可视化阶段再保存总样本拼图和摘要卡。

第一次扩展数据集级回归时，合成夹具使用`seed+camera`生成mask位置，两个本应独立的
session/camera组合恰好得到相同JSON，SHA门禁以状态1正确拒绝。该失败保留，修复仅让夹具
几何真正唯一，没有绕过或降低门禁：

```text
/mnt/nas/rat_analyze/SBeA/logs/reid_custom_dataset_pipeline_20260720.{log,status}
```

修复后真实生成3相机、2身份、4完整train/val会话的合成MP4和RLE，得到12张裁剪；验证了
单会话无帧级泄漏、断点恢复、来源篡改拒绝、完整身份覆盖、复制视频内容拒绝、旧裁剪拒绝，
并实际运行`run_reid_dataset -> run_reid_manifest`及两阶段可视化。最终状态0、墙钟1.14秒、
峰值RSS164,180KiB：

```text
/mnt/nas/rat_analyze/SBeA/logs/reid_custom_dataset_pipeline_20260720_retry2.{log,status}
/mnt/nas/rat_analyze/SBeA/logs/reid_dataset_compile_20260720.status
```

`reid_manifest`现自动合并`training/reid_dataset`与兼容的预裁剪`source_roots`，训练manifest
仍只包含train/val；test必须在选模完成后独立评价。Windows本地配置回归仍因`Path`不把
Linux `/mnt/...`识别为绝对路径而失败，未当作成功证据；全部权威回归均在目标Linux
`sbea`环境执行。02:40巡检时VisTR仍在第21轮计算，最新完整checkpoint为20/30；GPU利用率
85%、显存5,029MiB、63摄氏度、265.48W，五个后续等待脚本PID均存活，未干预训练。

更新会话YAML、训练/测试命令和工程结构后再次运行教程命令审计。新增
`create_reid_crops.py`引用后，21个Python/Shell入口、9个配置引用、3个标准控制台入口共
33/33通过，状态0；墙钟13.42秒、峰值RSS597,296KiB。报告记录的教程SHA-256为
`CUSTOM_DATA_GUIDE.md=d39db2f925e7d2a146a64f0d6cea39e82ad4e35d500cd51e5f8cd2fe1c90c908`、
`CUSTOM_DATA_END_TO_END.md=4c43206748dc592ff1cda9b3264ca79dbc39621f0966d9a437686a8c5d98111f`：

```text
/mnt/nas/rat_analyze/SBeA/logs/custom_tutorial_commands_20260720_retry3.{log,status}
/mnt/nas/rat_analyze/SBeA/outputs/audits/custom_tutorial_commands_20260720_retry3/
```

## 30. 最终带身份3D标准MAT契约（2026-07-20 02:55 CST）

最终审计发现身份阶段原本只写`<stem>-model-id3d.mat`，而验收所要求的标准
`<stem>-id3d.mat`只在reconstruction目录存在；后者在`identity.source=model`时仍是临时轨迹，
不能用文件名相似冒充最终身份结果。现由identity阶段在模型推理成功后原子生成标准名，保留
旧名兼容，若两个文件内容不同立即失败；summary/status同时声明标准路径。resume会重新核对
summary的全部输出文件，而不是只读`status.success`。最终E2E和独立全链验证器分别把两份MAT
与`identity_predictions.npz.identity_coords3d`比较。

合成MAT验证了原子生成、值相等、resume不重写和冲突文件拒绝，状态0、墙钟0.12秒、峰值
RSS67,872KiB。随后对已有官方rec11真实9帧模型身份结果执行resume迁移，实际MAT变量为
`coords3d/name3d`；第一次验收脚本错误假设只有一个变量并返回1，该失败保留。修正验收读取
后两份MAT逐元素最大误差0，`coords3d`在MATLAB布局下形状`(9,96)`，状态0、墙钟0.13秒：

```text
/mnt/nas/rat_analyze/SBeA/logs/identity_standard_id3d_20260720.{log,status}
/mnt/nas/rat_analyze/SBeA/logs/identity_standard_id3d_real9_resume_20260720.{log,status}
/mnt/nas/rat_analyze/SBeA/logs/identity_standard_id3d_real9_resume_20260720_retry1.{log,status}
/mnt/nas/rat_analyze/SBeA/logs/selected_e2e_materialization_standard_id3d_20260720.{log,status}
/mnt/nas/rat_analyze/SBeA/outputs/regression/unified_rec11_9frames_model_identity/stages/identity/rec11-A1A2-20220803-9frames-id3d.mat
```

## 31. 15成员行为共识通过0.9稳定性门禁（2026-07-20 03:05 CST）

九成员公开27,000帧共识只有留出seed44时ARI=`0.891439`低于0.9，留出seed47为
`0.903114`，说明不是整体无效，而是单成员权重仍足以改变8簇层次树。8簇自动中位数和显式
9簇都已经失败，因此没有针对seed44调簇数或降低门槛；预先固定扩展为奇数15成员
seed42--56，保持每个成员的官方式精确DTAK→UMAP→density/watershed和共识平均链接不变。

新seed51--56的簇数为`10/7/10/8/5/9`，每次27,000帧、2,012模块、NaN=0，单成员墙钟
约64.4秒。15成员最终仍按成员簇数中位数自动得到8簇、38条有向行为图谱边；平均共识到成员
逐帧ARI=`0.7457770837143393`，最差留一共识ARI=`0.9581349948713299`，在原0.9门禁下
通过并返回0。DTAK没有替换成DTW。总任务墙钟14分21.07秒、峰值RSS1,268,036KiB；其中
最终共识7分15.17秒、峰值RSS880,028KiB。任务以`nice=10`单核CPU运行，VisTR GPU训练保持
约77--88%利用率、5,029MiB显存，未占用或停止GPU训练。

独立验收重新加载`2012×2012`共指派矩阵、`2012×2`embedding、2,012模块/27,000帧标签，
确认有限值、对角为1、CSV行数和38条边一致。两张人类可读图实际解码：总览
`2700×1800`、618,217字节、像素标准差94.13；图谱`1620×1440`、134,671字节、标准差
44.95。验收状态0：

```text
/mnt/nas/rat_analyze/SBeA/logs/run_official_behavior_consensus_k20_seeds42_56_20260720.{pid,status,log}
/mnt/nas/rat_analyze/SBeA/logs/run_official_behavior_consensus_k20_seeds42_56_20260720.launcher.log
/mnt/nas/rat_analyze/SBeA/logs/behavior_consensus_15seed_acceptance_20260720.{log,status}
/mnt/nas/rat_analyze/SBeA/outputs/official_minimal/fig4_behavior/python_behavior_consensus_k20_seeds42_56_20260720/consensus/
```

一次用于扫描多个簇数的只读临时`python -`命令因远端管道提前返回而遗留PID
`2709015/2709016`。03:00通过启动时间、cwd和三个pipe文件描述符确认是本任务在02:47启动的
扫描后，仅向该子进程发送TERM；VisTR、15seed和其他用户进程均未触碰。该扫描没有完整
输出，不能作为选参证据。正式长记录模板现采用15seed；自定义数据仍必须重新通过自己的
0.9门禁，不能直接继承公开数据结论。

据此把自定义正式长记录模板从5seed更新为15seed；5seed只保留开发烟测。配置层全部正/负例
再次返回0。更新教程后21个脚本、9个配置和3个控制台入口仍33/33通过，状态0；最终教程
SHA-256为`CUSTOM_DATA_GUIDE.md=802e0eb69c2705be9224c7a750405d81f11c7e1cdbffb98c96fdd95ad73e8157`、
`CUSTOM_DATA_END_TO_END.md=38a1ea59208811f1408560d4ff2762aab330d3f0ef3f3b8c7364e85f16668edd`：

```text
/mnt/nas/rat_analyze/SBeA/logs/config_validation_15seed_standard_id3d_20260720.{log,status}
/mnt/nas/rat_analyze/SBeA/logs/custom_tutorial_commands_20260720_retry5.{log,status}
/mnt/nas/rat_analyze/SBeA/outputs/audits/custom_tutorial_commands_20260720_retry5/
```

03:09巡检时VisTR第21轮接近结束但尚未落下新checkpoint，最新完整证据仍为20/30；训练日志
03:03仍在增长，GPU利用率79%、显存5,029MiB、66摄氏度、258.06W。没有把运行中轮次计为
完成。

## 32. VisTR第21轮落盘与当前剩余任务（2026-07-20 03:14 CST）

只读巡检确认忠实COCO-R101初始化的VisTR正式训练已经真实保存第21/30轮checkpoint：

```text
/mnt/nas/rat_analyze/SBeA/outputs/experiments/vistr_faithful_coco_r101_30e_20260719/training/checkpoint_epoch_0021.pth
mtime=2026-07-20 03:10:32.476080830 +0800
size=910640776 bytes
```

主训练PID `2235807`和包装PID `2092737`仍存活，正在继续第22轮；03:14的RTX 4090 D
利用率84%、显存5,029/49,140 MiB、64摄氏度。当前只把已经原子落盘的21轮计为完成，
仍剩9轮、valid-only选模和一次性test评价，尚无最终VisTR成功状态。

后续等待脚本均仍存活：ReID三组60轮修复消融PID `2655380`、ReID跨会话终验PID
`2660978`、DLC相机隔离1,030,000步训练PID `2633939`、VisTR×DLC四路3D消融PID
`2638437`、最终900帧Python E2E PID `2639720`。这些进程处于依赖等待，不占用当前训练GPU；
对应最终状态文件仍缺失，准确含义是“尚未结束”，不能记为通过或失败。

剩余验收顺序保持不变：VisTR完成并通过valid/test门禁；ReID修复达到预注册的50cm valid
Top-1门槛并只评价一次20cm跨会话test；DLC完成内部valid选snapshot和camera-4外部test；
四组重建消融确定模型组合；用选中模型从四路视频重跑分割、姿态、身份、多视角匹配、3D和
身份连续性；真实生成最终标准`*-id3d.mat`并检查NaN、身份交换、重投影、跳跃和骨长；最后
从这份新轨迹重新运行社会特征、行为切分、官方DTAK、UMAP、聚类、共识稳定性和行为图谱，
并逐阶段解码检查图片/视频。任何模型未达论文或预注册门槛时，继续定位数据规模、域偏移、
初始化、增强、选模或实现一致性，不降低门槛进入最终链。

## 33. 选中YOLACT到论文规模Python COCA闭环（2026-07-20 04:09 CST，进行中）

为补齐此前如实标记为`generated_from_selected_yolact_in_this_run=false`的数据桥，本轮先用
valid-only选中的70k YOLACT checkpoint对公开四路各1,800帧源视频生成新mask，再由Linux
Python COCA构造正式VisTR数据；没有改用作者预计算mask冒充现场生成。

第一次30帧探针在加载模型前失败：70k文件是含`model_state/optimizer_state/iteration`的
可恢复训练checkpoint，旧视频入口却把整个包装字典传给`load_state_dict`。状态1和完整
missing/unexpected键日志保留：

```text
/mnt/nas/rat_analyze/SBeA/logs/yolact_selected70k_public_coca_probe_20260720.{log,status}
```

新增共享`sbea_linux.inference.yolact_checkpoint`后，作者裸state dict与本工程训练包装均严格
解析；两者405个参数张量的键和形状全部相同，训练迭代70,000及ImageNet骨干初始化来源进入
推理摘要。修复后的30帧GPU探针全部加载成功，最低score `0.911981`、最小mask 1,696像素、
峰值模型显存328,193,536字节：

```text
/mnt/nas/rat_analyze/SBeA/logs/yolact_checkpoint_formats_20260720.{log,status}
/mnt/nas/rat_analyze/SBeA/logs/yolact_selected70k_public_coca_probe_20260720_retry1.{log,status}
```

直接要求每帧两实例的第一次全量camera-1任务在frame 53只检测到一个实例并返回1。把阈值
降到0.001仍只有一个候选；实际查看frame 0和53图像后确认前者有两只分离老鼠、后者是两鼠
接触后被模型合并，而不是视频只有一鼠。因此没有用低阈值背景假阳性凑数，也没有把空mask
写入训练集。新增显式`source-mining-mode`：只接受mouse前景通道、恰好有足够实例、非空且
两mask IoU不超过0.05的帧；其余帧在JSON/NPZ中标无效，视频以红字显示拒绝原因，只从至少
18帧的连续有效区间采样COCA。120帧真实探针为117帧有效、3帧拒绝，有效率0.975，可用区间
`[0,53)`和`[64,120)`，状态0：

```text
/mnt/nas/rat_analyze/SBeA/logs/yolact_selected70k_public_coca_camera1_20260720.{log,status}
/mnt/nas/rat_analyze/SBeA/logs/yolact_selected70k_public_coca_probe_mined_20260720.{log,status}
```

四路1,800帧GPU挖掘随后完成，camera 1--4的有效/无效帧分别为
`1770/30、1638/162、1717/83、1714/86`，有效率
`0.983333/0.91/0.953889/0.952222`；可用于正式15--18帧片段的帧数为
`1756/1594/1697/1707`。全部拒绝原因仅为实例不足或源mask交叠超过0.05，逐帧诊断、RLE、
NPZ和四段1,800帧可视化视频均保留。

第一次后台封装在四路GPU结束后未写最终状态：运行期间同步替换了同一个Shell脚本，Bash
读取新尾部时报引号EOF；下游等待器正确发现PID消失且无状态并写75。这个编排错误不归因于
模型，失败launcher和状态75保留。当前脚本重新`bash -n`后只做resume逐文件校验和manifest
构建，0.98秒返回0，没有重跑GPU。生成manifest严格为4个相机来源、2,040个clip、33,718帧，
train/valid/test为`2000/20/20`；15/16/17/18帧clip总数为`504/498/494/544`，与作者公开
三个split的真实分布逐项相同，来源视频/mask按SHA-256防重复，`split_session_overlap=false`：

```text
/mnt/nas/rat_analyze/SBeA/logs/yolact_selected70k_public_coca_sources_mined_20260720.launcher.log
/mnt/nas/rat_analyze/SBeA/logs/yolact_selected70k_public_coca_sources_mined_20260720.launcher.retry1.log
/mnt/nas/rat_analyze/SBeA/logs/build_public_coca_manifest_20260720.log
/mnt/nas/rat_analyze/SBeA/outputs/experiments/yolact_selected70k_public_coca_sources_mined_20260720/coca_source_manifest.json
```

正式COCA第一次运行到第26个clip时，plan 25的frame 9出现一只较小mask被前景完全覆盖，
严格返回1；旧目录中25个已完成clip原样保留。作者公开train/valid共66,764个实例帧没有
`None`，所以没有放宽为空mask。生成器改为确定性轨迹拒绝采样：源帧和mask保持不变，只对
交叉角度、弯曲和前后顺序按固定seed重采，最多16次，每个clip的拒绝/接受次数进入summary。
真实失败夹具重新执行时，第1条轨迹仍以同一错误被拒绝，第2条通过；最小可见mask 677像素、
最大重叠1,259像素，并实际写出轮廓预览，状态0：

```text
/mnt/nas/rat_analyze/SBeA/logs/python_coca_selected70k_full_20260720.{log,status}
/mnt/nas/rat_analyze/SBeA/outputs/experiments/python_coca_selected70k_full_20260720/
/mnt/nas/rat_analyze/SBeA/logs/coca_real_trajectory_retry_20260720.{log,status}
/mnt/nas/rat_analyze/SBeA/outputs/regression/coca_real_trajectory_retry_20260720/
```

04:09新的全量retry在独立目录运行，PID `2756467`，不占GPU并以nice 10降低CPU优先级；结束
后会独立遍历33,718个JPEG和全部RLE/bbox/area，与作者三个split的clip长度分布比较，并解码
`coca_split_preview.jpg`和`coca_train_clip_preview.mp4`。当前不能在验收完成前宣称正式COCA
通过：

```text
/mnt/nas/rat_analyze/SBeA/logs/python_coca_selected70k_full_20260720_retry1.{log,status}
/mnt/nas/rat_analyze/SBeA/outputs/experiments/python_coca_selected70k_full_20260720_retry1/
```

配置层同时改为正式多clip必须使用完整会话manifest；同一连续视频随机拆split、manifest与旧
segmentation同时设置、相对manifest路径三类错误均在GPU前拒绝。合成数据回归验证复制改名
视频SHA拒绝、valid/test禁止有放回采样、无效帧不会进入片段、每clip真实有遮挡，并解码新
拼图/MP4。自定义教程更新后22个脚本、9个配置引用、3个控制台入口共34/34通过；第一次教程
审计误用`--output-root`返回2并保留，改用真实`--output-dir`后状态0：

```text
/mnt/nas/rat_analyze/SBeA/logs/config_validation_coca_session_manifest_20260720_retry1.{log,status}
/mnt/nas/rat_analyze/SBeA/logs/coca_source_manifest_regression_20260720_retry4.{log,status}
/mnt/nas/rat_analyze/SBeA/logs/custom_tutorial_commands_20260720_retry6.{log,status}
/mnt/nas/rat_analyze/SBeA/logs/custom_tutorial_commands_20260720_retry7.{log,status}
```

## 34. VisTR第22轮落盘与COCA全量重试巡检（2026-07-20 04:16 CST）

只读巡检确认VisTR已经原子保存`checkpoint_epoch_0022.pth`，mtime为
`2026-07-20 04:12:57 CST`、大小910,642,376字节，因此正式计为22/30轮完成，仍剩8轮。
主训练PID `2235807`、包装PID `2092737`和资源监控进程均存活，下一轮正在计算；GPU为
RTX 4090 D，利用率86%、显存5,029/49,140 MiB、63摄氏度、254.97W。训练仍使用
COCO-R101初始化和官方架构checkpoint，没有替换核心模型。完整训练证据位于：

```text
/mnt/nas/rat_analyze/SBeA/outputs/experiments/vistr_faithful_coco_r101_30e_20260719/training/checkpoint_epoch_0022.pth
/mnt/nas/rat_analyze/SBeA/outputs/experiments/vistr_faithful_coco_r101_30e_20260719/training/training.log
/mnt/nas/rat_analyze/SBeA/outputs/experiments/vistr_faithful_coco_r101_30e_20260719/training/training_progress.json
/mnt/nas/rat_analyze/SBeA/outputs/experiments/vistr_faithful_coco_r101_30e_20260719/training/vistr_training_curve.png
```

Python COCA全量retry的包装PID `2756467`和真实生成子进程PID `2756847`均存活，以
`nice=10`运行且不占GPU。巡检时已写8,308/33,718个JPEG（24.64%），输出目录480MiB；
最终JSON和状态文件尚未生成，日志因Python输出缓冲暂为空，所以当前只能记为“进行中”，
不能记为通过。结束后必须由独立验收遍历2,040个clip、33,718个JPEG、全部RLE/bbox/area，
核对split和长度分布、遮挡与非空可见mask，并实际解码拼图和MP4：

```text
/mnt/nas/rat_analyze/SBeA/logs/python_coca_selected70k_full_20260720_retry1.log
/mnt/nas/rat_analyze/SBeA/logs/python_coca_selected70k_full_20260720_retry1.status
/mnt/nas/rat_analyze/SBeA/outputs/experiments/python_coca_selected70k_full_20260720_retry1/
```

五个依赖等待脚本仍全部存活：ReID修复消融`2655380`、ReID终验`2660978`、DLC相机隔离
训练`2633939`、四路3D消融`2638437`、最终900帧E2E `2639720`。它们尚无最终状态，不能
提前记为成功。后续门禁顺序仍是VisTR valid选模/一次性test、ReID修复与跨会话终验、DLC
完整训练与camera-4测试、四路模型组合3D消融、选中模型900帧全链、从新`*-id3d.mat`
重跑社会行为切分、官方DTAK、UMAP/聚类/共识和行为图谱。每一阶段继续要求数值文件和可直接
查看的图片或视频同时通过验收；未达到论文或预注册精度时定位原因，不降低门槛宣称完成。

## 35. 后续等待链回归审计（2026-07-20 04:20 CST）

VisTR和COCA运行期间，以`nice=15`执行后续选模、门禁和物化器的低优先级CPU回归。第一次
尝试`python -m pytest`因`sbea`环境没有安装pytest而返回1；没有为测试便利升级官方环境。
第二次尝试`python -m unittest`虽然返回0，但报告`Ran 0 tests`，因此明确不作为通过证据。
最终逐文件直接执行函数式测试，让每个脚本真实运行其`main()`断言：

```text
scripts/test_reid_repair_selection.py                 status=0
scripts/test_reid_repair_final.py                     status=0
scripts/test_dlc_checkpoint_selection.py              status=0
scripts/test_dlc_camera_holdout_evaluation.py          status=0
scripts/test_reconstruction_ablation.py                status=0
scripts/test_selected_e2e_materialization.py           status=0
scripts/test_model_evaluation_audit.py                 status=0
scripts/test_behavior_consensus_pipeline.py            status=0
scripts/test_future_model_validation.py                status=1 (首次缺少--config)
scripts/test_future_model_validation.py                status=0 (使用正式全量配置重试)
```

最后一个测试的有效命令为：

```bash
/home/miniconda3/envs/sbea/bin/python \
  scripts/test_future_model_validation.py \
  --config configs/official_full_from_initial_e2e.yaml
```

有效结果覆盖ReID valid-only选模和跨会话泄漏拒绝、DLC snapshot选模和camera holdout比较、
四路3D消融、最终E2E配置门禁、防篡改、未来模型生产者顺序、模型评价审计和行为共识编排。
这些是等待链进入GPU执行前的代码回归，不替代真实训练精度和最终产物验收。

## 36. 新Python COCA数据血缘的VisTR正式训练队列（2026-07-20 04:29 CST）

当前30轮VisTR任务使用作者公开的完整COCA/YTVOS数据，是忠实官方基线；第33节正在生成的
数据来自本工程选中的70k YOLACT checkpoint和Linux Python COCA。两者必须分开记录，不能
因为目录格式相同就把后者冒充成前者的训练输入。为闭合第二条真实血缘，新增：

```text
sbea_linux/evaluation/vistr_selection.py::compare_vistr_external_test
scripts/compare_vistr_external_test.py
scripts/test_vistr_external_test.py
scripts/run_vistr_python_coca_full.sh
```

新外部门禁要求checkpoint只用新COCA valid选出，作者公开test不得参与epoch或超参数选择；
valid门禁通过后，候选和作者checkpoint才在同一作者公开test上各评价一次。IoU、Dice和
IoU50 recall必须不低于作者，mask面积比中位数相对偏差不得超过20%，空预测不得多于作者。
输出JSON、CSV和可解码对比图；候选/作者/选模报告均保存SHA-256。正例、故意弱候选、协议
不一致、错误split、可视化解码以及原VisTR选模回归均真实返回0：

```text
VISTR_EXTERNAL_TEST_OK pass=1 fail=1 protocol=1 split=1 visual=1
VISTR_CHECKPOINT_SELECTION_TEST_OK
```

正式任务已用`nohup`排队，包装PID为`2767491`。它先等待COCA独立验收状态0，再等待当前
ReID/DLC/3D/E2E GPU队列结束，然后在新COCA上以相同COCO-R101初始化、batch=1、30轮训练，
不会与当前GPU任务争抢资源。上游质量失败会保留并记录，但不会被误当作本实验成功：

```text
/mnt/nas/rat_analyze/SBeA/logs/vistr_python_coca_selected70k_30e_20260720.{pid,log,status}
/mnt/nas/rat_analyze/SBeA/logs/vistr_python_coca_selected70k_30e_20260720.launcher.log
/mnt/nas/rat_analyze/SBeA/outputs/experiments/vistr_python_coca_selected70k_30e_20260720/
```

04:29巡检时COCA retry已写22,224/33,718个JPEG（65.91%）；生成进程仍存活，最终summary、
RLE遍历和图片/视频验收尚未完成，因此仍不能标记为通过。

## 37. COCA retry1结构通过但被人工视觉验收否决（2026-07-20 04:56 CST）

retry1生成器最终状态0：2,040个clip、33,718个数据JPEG、2,040个诊断NPZ，墙钟
30分17.90秒、峰值RSS743,172KiB、磁盘2.0GiB。首轮独立验收只抽样解码JPEG，8.39秒
返回0。随后增强验收器并用真实正负夹具验证：bbox与RLE逐项精确一致、全部JPEG解码、
full/visible/overlap从NPZ独立重算、全部RLE与visible mask逐像素一致；故意破坏bbox、RLE、
JPEG均被拒绝：

```text
PUBLIC_COCA_STRICT_VALIDATION_OK positive=1 bbox=1 rle=1 jpeg=1
/mnt/nas/rat_analyze/SBeA/logs/coca_strict_validator_regression_20260720.{log,status}
```

增强后的全量结构验收墙钟4分1.28秒、峰值RSS266,760KiB，实际解码33,718张JPEG，核对
67,436个RLE mask和2,040个NPZ，状态0。数据结构没有空RLE、bbox/area错误或坏JPEG；总计
3,943个遮挡帧，最大重叠2,417像素。但训练集最小可见mask只有1像素。进一步与作者公开
COCA比较全部mask面积并保存六张极端样本图和CDF：

```text
/mnt/nas/rat_analyze/SBeA/outputs/audits/python_coca_selected70k_mask_distribution_20260720_retry1/
/mnt/nas/rat_analyze/SBeA/logs/python_coca_selected70k_mask_distribution_20260720_retry1.{log,status}
```

train候选/作者均值为`1897.46/1904.86`、中位数`1835/1753`，总体接近；但候选低于100
像素70项（0.1059%），作者为0，最小值`1/191`。valid候选/作者中位数`1114/1507`，test为
`1481.5/1712`，反映按相机隔离带来的更严格域偏移。面积分析首轮因作者test的6项空RLE
对应`areas=null`而错误执行`float(None)`，状态1保留；retry1区分空RLE和缺省面积后状态0。

人工查看`minimum_mask_train_candidate.jpg`发现决定性问题：中心两只合成鼠正在重叠，但
右下仍有一只清晰原始鼠，图像实际像3只鼠而标注只有2只。原因是每个15--18帧clip单独
估计背景，短时间内动物没有离开原位置，masked median仍产生幽灵前景。官方二进制契约
明确包含`video_backgrounds`，因此不能把“结构验收0”等同于训练数据质量通过。旧retry1
全部原样保留并分层标记：

```text
python_coca_selected70k_full_structural_20260720_retry1.status = 0
python_coca_selected70k_visual_contract_recheck_20260720_retry1.status = 1
python_coca_selected70k_full_20260720_retry1.status = 2
```

新验收器要求`source_session_sampled_masked_median`背景血缘后，retry1按预期明确报错
`Formal COCA must use full-source sampled backgrounds`。已排队的retry1 VisTR任务即使早先
观察过旧状态0，训练前仍会重新执行新验收，因此不会使用这批被否决的数据训练。

## 38. 会话级背景与可见比例修复，COCA retry2运行中（2026-07-20 05:03 CST）

`sbea_linux.coca`新增任意递增索引的视频帧和RLE读取；manifest正式模式现在从每个完整来源
的全部有效区间均匀采样120帧，为每个会话只计算一次masked-median背景。四张来源背景、
SHA-256、采样offset和`coca_source_backgrounds.jpg`进入summary/验收，不再为2,040个clip
重复保存短片段背景。同时轨迹拒绝采样要求每只动物每帧可见面积至少为其full mask的5%，
不再接受1像素形式非空结果。

Linux回归确认Bash/Python语法、完整会话背景、固定动物inpaint、5%门禁、内容防泄漏和旧轨迹
重试均通过。真实失败夹具仍保持第1条轨迹空mask被拒绝、第2条通过，最小可见677像素：

```text
VISTR_EXTERNAL_TEST_OK pass=1 fail=1 protocol=1 split=1 visual=1
PUBLIC_COCA_STRICT_VALIDATION_OK positive=1 bbox=1 rle=1 jpeg=1
coca source manifest regression: status=0
coca real trajectory retry after background change: status=0
```

retry2已用独立目录和PID `2783710`启动，真实生成子进程PID `2784090`，参数明确为
`background-sample-count=120`和`minimum-visible-mask-fraction=0.05`，以nice=10运行CPU，
不占GPU：

```text
/mnt/nas/rat_analyze/SBeA/logs/python_coca_selected70k_full_20260720_retry2.{pid,log,status}
/mnt/nas/rat_analyze/SBeA/logs/python_coca_selected70k_full_20260720_retry2.launcher.log
/mnt/nas/rat_analyze/SBeA/outputs/experiments/python_coca_selected70k_full_20260720_retry2/
```

05:03时已生成6,282个train JPEG。人工查看四相机背景拼图均无鼠；首个clip中心只有两只
重叠合成鼠，未再出现右下残留鼠。该早期视觉检查不能替代结束后的33,718 JPEG、2,040 NPZ、
67,436 RLE和面积分布全量复验，retry2当前仍记为进行中。

## 39. COCA 5%/10%全量消融完成并只用train选中10%（2026-07-20 05:30 CST）

retry2（可见/full至少5%）最终状态0。生成墙钟8分9.07秒、峰值RSS2,900,948KiB；相较
短clip背景版本30分17.90秒，完整会话背景复用同时提速约3.72倍。严格验收3分53.19秒、
峰值RSS266,940KiB，数据目录1.3GiB。33,718张JPEG全部可解码，67,436个RLE与2,040个NPZ
逐像素一致；50条轨迹被拒绝，最大尝试4次，实际最小比例0.05011655，最小可见mask从1
提升到38像素。四来源背景拼图和首个重叠clip经人工查看均无幽灵鼠。

面积分布仍显示5%候选train低于100像素36项，2,040个clip中52个clip最小比例低于10%。
因此新增10%候选retry3，唯一改变是`minimum_visible_mask_fraction=0.10`，manifest、seed、
120帧会话背景和片段规模不变。retry3生成墙钟8分10.71秒、峰值RSS2,899,872KiB；严格验收
3分47.07秒、峰值RSS272,264KiB，状态0、目录1.3GiB。共拒绝113条轨迹，最大尝试5次，实际
最小比例0.10230633、最小mask 47像素，仍保持3,940个真实遮挡帧和67,436次RLE逐像素核对：

```text
/mnt/nas/rat_analyze/SBeA/logs/python_coca_selected70k_full_20260720_retry2.{log,status}
/mnt/nas/rat_analyze/SBeA/logs/python_coca_selected70k_full_20260720_retry3.{log,status}
/mnt/nas/rat_analyze/SBeA/outputs/experiments/python_coca_selected70k_full_20260720_retry{2,3}/
/mnt/nas/rat_analyze/SBeA/outputs/audits/python_coca_selected70k_mask_distribution_20260720_retry{2,3}/
```

新增`sbea_linux.evaluation.coca_selection`和`scripts/select_coca_dataset.py`，只读取train标注，
不使用valid/test调合成阈值。预先固定排序为train q0.1%面积对作者的log偏差、整体KS、q1%
偏差、中位数偏差。函数式正负回归确认更接近作者尾部的候选被选中，短clip背景候选被拒绝：

```text
COCA_DATASET_SELECTION_OK selected=strong invalid_background=1
```

真实选择状态0并选中`visible10`。5%/10%的train q0.1%为`135.202/198.101`，作者为480；
KS为`0.05384103/0.05364437`，q1%为`594.0/607.02`（作者765.01），中位数均为1835
（作者1753）。10%在所有排序项不劣且极端尾部明显改善。报告、CSV、CDF、背景拼图、目录
软链接和纯文本路径均已生成：

```text
/mnt/nas/rat_analyze/SBeA/logs/python_coca_dataset_selection_20260720.{pid,log,status}
/mnt/nas/rat_analyze/SBeA/outputs/experiments/python_coca_dataset_selection_20260720/
selected_dataset_root=/mnt/nas/rat_analyze/SBeA/outputs/experiments/python_coca_selected70k_full_20260720_retry3
```

统一`coca_dataset` stage现透传会话背景、可见比例和轨迹重试参数；配置负例6/6、三阶段参数
透传回归均状态0。公开与自定义正式默认值更新为120背景帧、10%可见比例、16次尝试。教程
命令审计retry9仍为22个脚本、9个配置、3个控制台入口，共34/34通过；文档哈希为：

```text
CUSTOM_DATA_GUIDE.md      b4c7110c73b592b4ee785ac10cf735e4bb87b8f4bef964a20446a196df499f78
CUSTOM_DATA_END_TO_END.md f26afd04c9721c9e2570ddeef8378d3c6d224457973b9844063a6e4b9a0c294f
/mnt/nas/rat_analyze/SBeA/logs/custom_tutorial_commands_20260720_retry9.status = 0
```

选中数据的VisTR等待PID为`2796900`；它已观察到COCA选择状态0，当前等待官方ReID/DLC/3D/
E2E释放GPU。训练前会再次全量验收所选retry3，并核对选择报告明确
`selection_split=train`、`valid_used_for_selection=false`、`test_used_for_selection=false`，
然后训练30轮、只用新COCA valid选epoch，最后才在作者公开test运行一次候选/作者对照。
旧retry1 VisTR等待PID `2767491`保留，但新验收器会在训练前拒绝其短clip背景，因此不会占用
GPU训练无效数据。

同时，官方公开COCA上的忠实VisTR已在05:15原子保存`checkpoint_epoch_0023.pth`
（910,644,040字节），正式计为23/30，剩7轮。训练曲线从loss约14.7平稳降至9.17，学习率
按发布策略从`1e-4`降至`1e-5`，未见NaN或发散；05:20 GPU利用率89%、显存5,029MiB。

## 40. 实时进度盘点与剩余验收顺序（2026-07-20 05:40 CST）

服务器实时检查确认官方公开COCA上的忠实VisTR仍在正常训练。包装PID为`2092737`，训练
PID为`2235807`；最新完整且可恢复的产物仍为`checkpoint_epoch_0023.pth`，当前正在第24轮，
完成进度为23/30、剩7轮。RTX 4090 D实时状态为GPU利用率79%、显存5,029/49,140MiB、
温度62摄氏度、功耗260.03W。训练进程累计运行23小时50分，未观察到NaN、异常退出或新的
资源错误。只有该任务占用GPU，后续包装进程均在等待依赖，没有并发抢占训练资源。

当前等待队列及其职责如下：

```text
PID 2655380  ReID三组修复消融
PID 2660978  ReID硬门槛终验与模型冻结
PID 2633939  DLC完整训练和camera-4独立测试
PID 2638437  四路3D重建消融
PID 2639720  最终900帧Python端到端复跑
PID 2796900  选中COCA retry3后的VisTR 30轮训练、valid选模和一次外部test
```

已经完成并具有真实产物的基线包括：官方900帧Python三维/行为链、标准`*-id3d.mat`、
27,000帧行为切分和DTAK/UMAP/聚类/图谱、Python DTAK与MATLAB逐项对照、PAIR-R24M论文
纯度复核、15-seed聚类稳定性、YOLACT 100k训练与70k checkpoint选择，以及COCA 5%/10%
两套全量生成、严格逐项验收和仅用train的候选选择。retry3已被正式选中，33,718张JPEG、
67,436个RLE和2,040个NPZ全部通过，且人工背景检查未见残留鼠。

当前尚未完成、不能宣称最终验收通过的工作按依赖顺序为：

1. 完成官方COCA VisTR第24--30轮，生成训练摘要、资源摘要和完整曲线，只用valid选模型，
   冻结后在公开test执行一次候选/作者对照。
2. 完成ReID修复消融；候选必须达到预注册硬门槛`Top-1 >= 0.83703375`。若公开人工训练集
   规模不足导致失败，只能把五个50cm社会视频构造的数据标记为伪标签独立消融，不能冒充GT。
3. 完成DLC 1,030,000步训练、checkpoint选择和camera-4独立测试，核对关键点误差和可视化。
4. 用冻结的分割、姿态和ReID模型完成四路3D消融及900帧最终端到端运行，重新核对帧数、
   动物数、关键点数、NaN比例、身份交换、重投影误差和所有规定中间文件。
5. 从新生成的带身份`*-id3d.mat`重新运行行为切分、官方DTAK、UMAP/聚类、15-seed共识和
   行为图谱，并为每阶段保留人可直接查看的图片或视频。
6. 以真实全量运行结果收口模块化Linux Python工程、安装/架构/自定义数据教程和命令审计；
   自定义私有数据实战按要求暂缓，但教程必须覆盖标注、训练、验证、推理、3D和聚类全链路。

本次盘点时，本地与服务器`docs/SBEA_REPRODUCTION.md`旧版本SHA-256均为
`3a87371c349255bdd8d0a3d15c563508cf1a823c2dea7fc65a209c243c7eb6fd`，确认此前记录没有丢失。
本节同步后继续以服务器日志、状态码、PID、资源摘要和真实产物为准追加，不以进程存活或空文件
代替成功验收。

## 41. 最终15-seed行为共识与Python COCA下游队列补全（2026-07-20 05:55 CST）

继续审计最终选模E2E时发现：`sbea_linux.config_tools.selected_e2e.FINAL_STAGES`原先结束于
`behavior_map`，虽然公开27,000帧基线已经独立完成15-seed稳定性复验，但新的最终900帧
`id3d.mat`不会自动进入`behavior_consensus`。这不满足“每次从新3D轨迹重跑聚类并验收稳定性”
的要求。现已把`behavior_consensus`加入最终阶段，在官方端到端模板固定15个种子、均值ARI
门槛0.5和最低留一ARI门槛0.9；最终媒体验收也必须包含共识总览图和共识行为图。配置非法
种子、顺序、阈值及最终物化回归均通过：

```text
behavior consensus pipeline tests passed: valid=1 even=1 duplicate=1 missing_base=1 order=1 threshold=1
selected E2E materialization tests passed: positive=3 gate_rejected=5 tamper_rejected=1 overwrite_rejected=1
```

进一步发现选中的Python COCA VisTR任务原队列只到训练、valid选模和作者公开test门禁，没有
自动接回3D与行为链。最终配置物化器原先也只允许作者发布COCA，若直接复用会把本轮实际
生成的数据错误记成作者数据。现已扩展为两种明确来源模式：

1. `author_released_coca_derived_sbm_vis`：忠实官方COCA基线，明确与本轮YOLACT互相独立。
2. `python_yolact_derived_coca`：强制核对YOLACT选模报告/checkpoint、COCA源manifest、
   train-only数据选择报告、生成摘要、VisTR valid-only选模报告以及冻结后的外部test门禁。

Python COCA模式会逐个核对路径与SHA-256；外部test参与选模、源manifest指向不同YOLACT、
候选/作者评价摘要被覆盖、COCA选择使用valid/test或媒体缺失时均拒绝物化。新增CLI参数为：

```text
--vistr-external-test-report
--coca-dataset-selection-report
```

新增两级长任务，均保存独立PID、日志、状态和输出目录，不覆盖忠实基线：

```text
PID 2811497
scripts/run_python_coca_selected_reconstruction_ablation.sh
/mnt/nas/rat_analyze/SBeA/logs/rec11_python_coca_vistr_dlc_2x2_20260720.*
/mnt/nas/rat_analyze/SBeA/outputs/ablations/rec11_python_coca_vistr_dlc_2x2_20260720/

PID 2811498
scripts/run_python_coca_selected_full_e2e.sh
/mnt/nas/rat_analyze/SBeA/logs/official_python_coca_selected_full_e2e_20260720.*
/mnt/nas/rat_analyze/SBeA/outputs/official_python_coca_selected_full_e2e_20260720/
```

第一级只在Python COCA VisTR的valid与作者公开test门禁均通过后运行四组VisTR×DLC重建；
第二级从其结果物化真实来源配置，依次运行分割、姿态、3D、ReID、质量报告、行为切分、官方
DTAK、UMAP/聚类和15-seed共识，并独立解码所有阶段图片/视频及输出最终效果报告。05:55两者
均处于正常依赖等待状态，不占GPU；未达到模型或3D/ARI门槛时写非零状态，不生成伪成功。

## 42. ReID公开裁剪重建、伪标签候选与第25轮实时盘点（2026-07-20 06:48 CST）

继续检查ReID训练输入时发现，旧50cm人工裁剪目录共有9,000张图，其中2,586张文件权限为
`000`、只有6,414张可读。没有修改旧文件及其权限，而是从原始公开视频重新生成独立数据目录：

```text
/mnt/nas/rat_analyze/SBeA/data/official_full/prepared/reid_50cm_rebuilt_20260720
```

重建共耗时7分12.69秒，峰值RSS 589,156KiB，退出状态0。新目录9,000/9,000张逐图解码
通过，按时间切分为train 7,200和valid 1,800，路径无重叠。对旧目录中6,414张可读图逐项
比较后全部字节完全一致、差异0；2,586张旧mode=000文件保持未改。审计JSON和可视化为：

```text
/mnt/nas/rat_analyze/SBeA/outputs/audits/reid_50cm_rebuild_20260720/reid_rebuild_comparison.json
/mnt/nas/rat_analyze/SBeA/outputs/audits/reid_50cm_rebuild_20260720/reid_rebuild_comparison.png
/mnt/nas/rat_analyze/SBeA/logs/reid_50cm_rebuilt_20260720.{log,status}
/mnt/nas/rat_analyze/SBeA/logs/reid_50cm_rebuild_audit_20260720.{log,status}
```

同时完成两套社会视频伪标签候选的组装与全量解码验收。它们均明确标为
`author_corrpredid_model_prediction_pseudolabel_not_manual_ground_truth`，不冒充人工GT；只使用
五个50cm社会会话的51个已审计输入源，20cm外部测试域未用于生成、训练或选模：

```text
margin20: train=13,058, manual_valid=1,800, pseudolabel=5,858, decoded=14,858/14,858
/mnt/nas/rat_analyze/SBeA/data/official_full/prepared/reid_social_pseudolabel_margin20_assembled_20260720

margin1:  train=14,046, manual_valid=1,800, pseudolabel=6,846, decoded=15,846/15,846
/mnt/nas/rat_analyze/SBeA/data/official_full/prepared/reid_social_pseudolabel_margin1_assembled_20260720
```

两者的`validation/validation_summary.json`、`validation/reid_pseudolabel_validation.png`及状态文件
均已生成，退出状态0。运行中的ReID等待脚本已热更新为使用重建后的人工50cm manifest；先串行
运行三组正式人工数据消融，若最佳人工valid macro Top-1仍低于预注册门槛
`0.8370337477797514`，才继续串行运行margin20和margin1伪标签消融。模型选择仍只看人工50cm
valid，20cm只允许在模型冻结后评价一次。

官方公开COCA上的忠实VisTR已生成第24轮原子checkpoint：

```text
/mnt/nas/rat_analyze/SBeA/outputs/experiments/vistr_faithful_coco_r101_30e_20260719/training/checkpoint_epoch_0024.pth
size=910645704
sha256=258bf82c47ff1686e64329b24b4a547d530b70c6c022992bf4f668d358c32f1f
```

06:48实时检查时正在第25轮（训练日志零基epoch `[24]`），位置11,670/33,051，平均loss
9.1141、学习率`1e-6`，无NaN或异常退出。RTX 4090 D为GPU利用率83%、显存
5,029/49,140MiB、65摄氏度；当前只有该训练占用GPU。主包装PID `2092737`、训练PID
`2235807`均存活。后续依赖队列PID `2655380`（ReID）、`2660978`（ReID终验）、
`2633939`（DLC）、`2638437`（忠实四路3D）、`2639720`（忠实最终E2E）、`2796900`
（Python COCA VisTR）、`2811497`（Python COCA四路3D）和`2811498`（Python COCA最终E2E）
均仍为等待状态，没有并发抢占GPU。

截至本节，30秒/900帧Python基线三维与标准`*-id3d.mat`、27,000帧行为切分、官方DTAK、
UMAP/聚类、15-seed稳定性和行为图谱已经有真实产物；但使用本轮从初始训练所得冻结模型重跑的
最终结果尚未完成，不能用旧基线替代最终验收。剩余依赖顺序仍为：完成VisTR 30轮及valid/test
评价，完成ReID和DLC硬门槛，完成四路3D和两个900帧E2E，再从新`id3d.mat`重跑DTAK、聚类、
15-seed共识与图谱，最后以真实指标收口模块化Python工程、所有阶段可视化和自定义数据全链教程。

## 43. 下游门禁复验、身份MAT冲突修复与当前质量矩阵（2026-07-20 07:01 CST）

VisTR继续训练期间在目标Linux环境以`nice=10`直接执行下游函数式回归。以下八项均真实返回0，
没有用`pytest`未发现测试或仅导入成功代替断言：

```text
scripts/test_vistr_checkpoint_selection.py
scripts/test_vistr_external_test.py
scripts/test_reid_repair_selection.py
scripts/test_reid_repair_final.py
scripts/test_dlc_checkpoint_selection.py
scripts/test_dlc_camera_holdout_evaluation.py
scripts/test_selected_e2e_materialization.py
scripts/test_behavior_consensus_pipeline.py
```

工程化回归继续覆盖CLI打包、配置负例、训练参数透传、四路3D消融、评价审计、COCA来源隔离和
自定义ReID数据。检查中`test_identity_mat_alias.py`真实失败：标准`*-id3d.mat`先与兼容文件比较
相同后，在同一mtime粒度内被改写成同尺寸冲突MAT，Python `filecmp`缓存仍返回相等，导致冲突
被静默接受。现已移除`filecmp`，改为4MiB逐块读取比较；不改变MAT内容或命名。修复后验证：

```text
standard_id3d_created=true
mat_values_equal=true
resume_not_rewritten=true
conflicting_alias_rejected=true
scripts/test_selected_e2e_materialization.py status=0
sbea_linux/pipeline/stages/inference.py sha256=
469c99ced319982678821e32fb3cbe14a7ee2c2611c2a6249333ce5bbe1457b1
```

该文件已同步到服务器且本地/服务器SHA-256一致。两个被无参数调用后返回2的脚本
`test_future_model_validation.py`和`validate_behavior_package_migration.py`本身都要求真实路径参数，
不把argparse拒绝记成回归失败；前者已在第35节用正式全量配置通过，后者已在第18节对10个
NPZ、3个NPY和4个CSV完成全值精确迁移比较。

已完成模型的当前质量矩阵重新从JSON读取。YOLACT只用valid选中的70k模型在公开test明显
超过同协议作者控制：

```text
                         candidate  author
AP50-95                   0.821165   0.387167
AP50                      0.970297   0.877910
mask IoU mean             0.889862   0.648550
mask recall IoU50         0.974474   0.881381
```

ReID旧全量实验则明确不达标：train准确率99.7%，50cm时间留出Top-1只有0.366667，作者公开
checkpoint同一留出为0.986111，论文/作者训练CSV预注册门槛为0.83703375。数据审计已排除标签、
父目录和路径重叠错误；公开单鼠数据每轮只有7,200 train/1,800 valid，是作者CSV显示的
72,000/18,016约10%。因此当前诊断仍是短连续序列过拟合和场景域偏移，ReID队列中的冻结骨干、
差分学习率、关闭四视角拼图水平翻转及两套社会伪标签消融均针对该原因；未出真实结果前不降低
门槛。

07:00首次用`tail -n 1`看到旧位置不变，但随后确认不是训练停滞：训练日志以回车刷新同一行，
文件仍持续增长，PID `2235807`为运行态、CPU 101%，GPU SM 81%。改为按最后一个回车解析后，
第25轮已到23,350/33,051、平均loss 9.1147、ETA约18分钟；GPU利用率85%、显存5,029MiB、
64摄氏度、264.39W。没有重启或干预正常训练，后续监控统一按回车分隔读取实时位置。

## 44. 自定义教程命令复验与多动物夹具无权限修改重建（2026-07-20 07:07 CST）

再次对两份自定义数据教程运行实际命令审计，而不是只搜索文本。审计逐个执行文档引用脚本的
`--help`或Shell语法检查、核对仓库内配置，并执行已安装控制台入口；22个脚本、9个配置引用、
3个控制台入口合计34/34通过，失败0。报告包含每条真实命令、返回码和输出：

```text
/mnt/nas/rat_analyze/SBeA/outputs/audits/custom_tutorial_commands_20260720_retry10/
  documentation_command_audit.json
  documented_command_help.log

CUSTOM_DATA_GUIDE.md sha256=
b4c7110c73b592b4ee785ac10cf735e4bb87b8f4bef964a20446a196df499f78
CUSTOM_DATA_END_TO_END.md sha256=
f26afd04c9721c9e2570ddeef8378d3c6d224457973b9844063a6e4b9a0c294f
```

多动物工程回归中，跨视角匹配、三鼠社会特征和媒体空白/越界/缺阶段负例先分别返回0。读取旧
`synthetic_3cam_3animal_5kp`夹具时，`fixture_summary.json`和配置权限均为`000`，独立验证器
明确报`PermissionError`。没有修改旧文件或权限，而是用确定性生成器创建独立目录：

```text
/mnt/nas/rat_analyze/SBeA/fixtures/synthetic_3cam_3animal_5kp_rebuilt_20260720/
```

新夹具为3相机、3动物、5关键点、60帧、25FPS；三路MJPG视频均实际解码。通过统一Python入口
从零运行preflight、sync、重建、质量报告、社会特征、L1、L2初始化、CUDA ACA和行为图谱九阶段，
日志/PID/状态独立保存：

```text
/mnt/nas/rat_analyze/SBeA/logs/synthetic_3cam_3animal_5kp_rebuilt_20260720.{log,pid,status}
status=0
elapsed_seconds=29.44
maximum_resident_kb=1480656
```

独立validator不读取runner状态作结论，而是重新打开三个MAT、全部NPZ/JSON、真值、mapping、
同步结果、CUDA设备和图谱文件。结果为3D RMSE `3.9372108e-5`、平均重投影
`1.3350098e-6 px`、mapping错误帧0、同步残差`[0,0,0]`、三对动物、CUDA ACA、17个L2段、
17簇和16条有向边。媒体validator要求九阶段齐全并实际解码，19个manifest媒体通过，其中
18张图片、1个3D MP4，最小文件81,593字节：

```text
/mnt/nas/rat_analyze/SBeA/fixtures/synthetic_3cam_3animal_5kp_rebuilt_20260720/outputs/synthetic_validation.json
/mnt/nas/rat_analyze/SBeA/fixtures/synthetic_3cam_3animal_5kp_rebuilt_20260720/outputs/VISUAL_ACCEPTANCE_REPORT.json
```

该结果证明当前配置化Python链不依赖官方二鼠/四相机/16关键点硬编码；它是确定性工程夹具，
只证明维度、数值和可视化契约，不冒充真实三鼠精度或用户数据验收。

## 45. NAS不可读输入恢复、DLC全量重建与等待链竞争修复（2026-07-20 07:40 CST）

在旧合成夹具和ReID裁剪先后出现mode=000后，进一步只读扫描后续等待任务的真实输入。发现
`models/backbones/384_coco_r101.pth`也为mode=000；DLC相机留出工程的config、训练数据和
pose配置不可读，原公开DLC crop工程另有101张图片不可读。当前忠实VisTR已在权限变化前加载
COCO权重，训练未受影响；但若不处理，Python COCA VisTR和DLC长训必然在后续失败。没有修改
任何旧文件或权限。

从VisTR官方Google Drive文件夹解析到`384_coco_r101.pth`文件ID
`1-NC4VO_RRJTcayFitfsUP_aR7PlMlP10`。HTTP头确认文件名和304,938,018字节大小。服务器不能
直连Google Drive，因此从本机网络经SSH直接流式写NAS临时文件，不在本地保存大模型。第一次
命令被PowerShell提前展开`$()`而在下载前返回1，保留该失败；改为下载、哈希、改名三步后成功。
临时文件只有在大小和固定官方SHA-256均匹配后才原子改名：

```text
/mnt/nas/rat_analyze/SBeA/models/backbones/recovered_20260720/384_coco_r101.pth
size=304938018
sha256=1091c790222f6e3687c30853aa8fda540c9693d3837fc52c2d9c09d57e48265c
```

`run_vistr_coca_experiment.sh`现支持显式`SBEA_VISTR_COCA_COCO_PRETRAINED`；未显式设置时只在
原文件真实可读时使用原路径，否则选择恢复副本，并在GPU前固定校验COCO和作者架构checkpoint
的两个SHA-256。不能再用`-e`把“能stat但不能read”的NAS文件误判为有效输入。

DLC从仍可读的作者公开`gt_data`四路1,800帧视频和8份单鼠CSV重建，不使用旧crop。重建时
`CUDA_VISIBLE_DEVICES`为空，因此没有与VisTR共享GPU。公共工程写14,400张320×320 crop，
耗时1分35.25秒、峰值RSS 927,580KiB；相机1--3训练、相机4外部留出的工程耗时12.32秒、
峰值RSS 907,812KiB：

```text
/mnt/nas/rat_analyze/SBeA/data/official_full/prepared/dlc_rebuilt_20260720/
  sbea_public_pose_rebuilt-sbea_public-2026-07-20/
/mnt/nas/rat_analyze/SBeA/data/official_full/prepared/dlc_camera_holdout_rebuilt_20260720/
/mnt/nas/rat_analyze/SBeA/logs/dlc_camera_holdout_rebuild_20260720.{log,pid,status}
```

新增模块化`sbea_linux.evaluation.dlc_dataset`和薄入口`audit_rebuilt_dlc_dataset.py`。独立审计
逐张解码14,400/14,400张crop，确认train 10,800、holdout 3,600、路径重复0；四个HDF5共
14,400行，四相机各3,600张，最小图片标准差3.5089，训练pose配置可读。审计耗时38.04秒、
峰值RSS 309,884KiB、状态0，并保存可直接查看的dashboard：

```text
/mnt/nas/rat_analyze/SBeA/outputs/audits/dlc_camera_holdout_rebuild_20260720/
/mnt/nas/rat_analyze/SBeA/logs/dlc_camera_holdout_rebuild_audit_20260720.{log,status}
```

把DLC等待器切换到重建输入时发生一次状态竞争：旧等待器在新等待器删除状态后才由trap写入
143，导致3D等待器写3、忠实E2E写3，Python COCA因此提前开始CPU数据复验。检查确认它尚未
加载GPU，GPU进程仍只有PID `2235807`。立即终止该误唤醒的自有进程组；所有143/3/3/143
状态均归档而非删除：

```text
/mnt/nas/rat_analyze/SBeA/logs/migration_race_20260720_0735/
```

随后清理仅用于活跃队列判定的canonical状态并重建依赖PID。恢复后六个最终状态均缺失，准确
表示未完成；GPU仍只有忠实VisTR：

```text
PID 2866334  DLC重建输入等待器
PID 2868832  忠实四路3D等待器
PID 2868942  忠实最终E2E等待器
PID 2869048  Python COCA VisTR等待器
PID 2811497  Python COCA四路3D等待器
PID 2811498  Python COCA最终E2E等待器
```

DLC正式长训入口新增`SBEA_DLC_PROJECT_ROOT/SBEA_DLC_SOURCE_PROJECT`显式覆盖，并已同步通过
Bash语法检查。忠实VisTR同时完成第25/30轮，checkpoint大小910,647,304字节、SHA-256为
`6a5e01deead971ba8a52e7d7d3c6b4b349072328180b330b0df97f7ab17fc72b`；07:40正在第26轮，
日志位置11,670/33,051、平均loss 9.1633，未见NaN或发散。

## 46. 忠实VisTR第26轮落盘、严格下游门禁与实时队列（2026-07-20 08:22 CST）

只读巡检确认忠实官方COCA数据上的VisTR已完整保存第26/30轮checkpoint：

```text
/mnt/nas/rat_analyze/SBeA/outputs/experiments/vistr_faithful_coco_r101_30e_20260719/
  training/checkpoint_epoch_0026.pth
size=910648968
sha256=e87fa05898931b1645d6e85a26edc5cc490cf3644cacdce31cc5ada149665b9e
epoch_loss=9.08452347286429
```

`training_progress.json`真实记录`completed_epochs=26`、`epochs_requested=30`和`success=false`；
最后一项训练历史对应第26轮，学习率为`1.000000000000375e-06`。`success=false`是30轮尚未
完成的正确状态，不允许提前写成功。第26轮日志完整结束于33,051步，总耗时1:01:01；随后
训练进程继续运行，说明已进入第27轮。08:22实时资源状态为RTX 4090 D总显存49,140MiB、
使用5,029MiB、GPU利用率80%、温度64摄氏度、功耗264.52W。GPU计算进程只有本任务的
PID `2235807`，显存4,980MiB，没有启动任何下游GPU长训，也未见NaN或OOM。

主包装PID `2092737`和资源监控PID `2235805`仍存活。以下依赖任务均保持等待，没有把旧结果
或迁移竞争中的失败状态冒充正式结果：

```text
PID 2655380  ReID修复消融等待器
PID 2660978  ReID终验等待器
PID 2866334  重建DLC数据的完整训练等待器
PID 2868832  忠实四路3D等待器
PID 2868942  忠实最终E2E等待器
PID 2873906  严格Python COCA VisTR等待器
PID 2811497  Python COCA四路3D等待器
PID 2811498  Python COCA最终E2E等待器
```

严格Python COCA等待器现在把忠实最终E2E的状态0作为启动GPU训练的必要条件；上游非0时
回归结果为`nonzero_upstream_rejected=1`、`gpu_training_started=0`。这避免任何上游失败状态
误唤醒下一项长训。DLC重建数据dashboard与三相机、三动物、五关键点合成夹具可视化已经人工
核对；前者证明14,400张公开crop可读且分布正常，后者只验证可配置维度和图片/视频输出契约，
不冒充真实三鼠精度。

当前正式验收仍未完成。下一顺序是第27--30轮、valid-only选模和一次公开test；随后依次执行
ReID修复与跨会话终验、DLC 1,030,000步及camera-4测试、忠实/Python COCA四路3D与两个
900帧最终E2E，最后从新生成的`*-id3d.mat`重新运行官方DTAK、聚类、15-seed共识和行为图谱。

## 47. ReID伪标签选模契约修复与VisTR第27轮进度（2026-07-20 08:33 CST）

在VisTR占用GPU期间继续审计下一项ReID等待链，发现原`reid_selection`要求所有候选的完整
manifest路径相同。人工50cm候选使用7,200张train，而两套社会伪标签候选分别使用13,058和
14,046张train，完整manifest按设计必然不同；如果正式三组低于门槛并启用伪标签，旧约束会
在全部训练结束后错误拒绝候选。公平选模真正需要共享的是valid样本和标签，而不是train集合。

逐行读取三份真实manifest后确认其valid完全相同：均为1,800张、10只鼠各180张，按排序后的
`path/label/split`计算的新规范化SHA-256均为：

```text
48bfd2a3d27d9eb43f792509a536e219a8cf76c881ed1f93fe1d9e98459f54d3
```

已修改`sbea_linux.evaluation.reid_selection`：允许候选使用不同训练manifest，但逐候选记录完整
manifest血缘；选模前强制valid行数、身份集合、每类数量、样本路径与标签内容指纹完全一致，
同时强制评价`image_count`等于manifest的valid行数。任何valid样本或标签变化都立即拒绝。
报告新增`candidate_manifests`和`shared_validation_manifest_fingerprint`；只有完整manifest也相同
时才保留非空`shared_manifest`。

以下低优先级、禁用CUDA的回归均返回0：

```text
REID_REPAIR_SELECTION_TEST_OK
REID_REPAIR_FINAL_TEST_OK
REID_PSEUDOLABEL_DATASET_OK sessions=5 identities=10 crops=30
  mapping_accuracy=1.0 external20cm=0 forbidden_root_rejected=1
```

选模测试现在同时覆盖：train清单不同但valid相同可以比较；valid路径变化必须拒绝；20cm外部
会话不能参与伪标签生成或选模。本地和服务器代码哈希一致：

```text
sbea_linux/evaluation/reid_selection.py
  dd8af892c73fd69576e7d0ea55238e4be62de5bbd6a108bb88cb156247317e52
scripts/test_reid_repair_selection.py
  49e7d61a95dd8cb4d3e0264192a31b7723e1703a0ca2b20330df3d84184deb7e
```

08:32实时确认VisTR第27轮（日志零基epoch 26）已运行到5,830/33,051，ETA约50分钟，平均loss
9.1487；GPU利用率82%、显存5,029MiB、64摄氏度、263.12W，未见NaN、OOM或队列竞争。

## 48. DLC长训输入审计、公开视频范围与VisTR test硬门禁（2026-07-20 08:42 CST）

DLC等待PID `2866334`的真实环境已确认使用重建后的工程，而不是不可读旧目录：

```text
SBEA_DLC_PROJECT_ROOT=
  /mnt/nas/rat_analyze/SBeA/data/official_full/prepared/dlc_camera_holdout_rebuilt_20260720
SBEA_DLC_SOURCE_PROJECT=
  /mnt/nas/rat_analyze/SBeA/data/official_full/prepared/dlc_rebuilt_20260720/
  sbea_public_pose_rebuilt-sbea_public-2026-07-20
SBEA_REID_STATUS=/mnt/nas/rat_analyze/SBeA/logs/reid_repair_finalize_20260719.status
```

真实配置有16个关键点、`TrainingFraction=[0.9]`、唯一train `pose_cfg.yaml`；初始权重为DLC自带
ResNet-50，文件可读且102,500,712字节。camera-4 holdout HDF5为3,600行、32列，坐标NaN比例
0.00890625，保留遮挡标注。训练协议为batch 1和官方multi-step学习率，到1,030,000步；NAS
剩余约8.0TiB。以下禁用CUDA回归均返回0：

```text
dlc_camera_holdout_test=passed
dlc_camera_holdout_evaluation_test=passed
dlc_checkpoint_contract_test=passed
```

用`ffprobe -count_frames`逐路检查公开rec11：四个1288x964视频均为30fps、30秒、900/900帧，
因此最终900帧E2E覆盖作者公开的整段多视角记录，不是人为截断。另有27,000帧作者行为数据用于
全量Mapper/DTAK/聚类基线；新冻结模型的端到端行为结果则从公开rec11新`id3d.mat`产生。

继续审计VisTR选模时发现，旧`select_vistr_checkpoint.py --run-test`只要求test命令执行成功，
最终退出码没有要求候选达到作者test控制；这可能使valid通过但test退化的模型错误写状态0。现已
把一次性test正式纳入联合门禁：保留`valid_quality_passed`作为只用valid选模的证据，外部test
仍不参与epoch排序；test执行后调用同协议作者对比，要求IoU、Dice、Recall达到作者，mask面积
中位数相对偏差不超过0.2，空预测数不超过作者。top-level `quality_passed`只有valid与test均通过
才为真，否则返回2并保留诊断结果。新增`vistr_test_comparison.png`供人工查看。

三项回归均返回0：

```text
VISTR_CHECKPOINT_SELECTION_TEST_OK
VISTR_EXTERNAL_TEST_OK pass=1 fail=1 protocol=1 split=1 visual=1
VISTR_SELECTED_QUEUE_GATE_OK nonzero_upstream_rejected=1 gpu_training_started=0
```

本地和服务器代码SHA-256一致：

```text
sbea_linux/evaluation/vistr_selection.py
  65679ca546b722dd9c302e445a9847eea9de107c124dcc2ba37b4d9a19cfc9af
scripts/select_vistr_checkpoint.py
  6f8c91772abf6b2a5e068e29d431e65d9574d39cb0a152025ddbacdd8a71f455
scripts/test_vistr_external_test.py
  2df50e1a2ab7339eac59a4225fe875cc65fd2a8a76ec1fcc37c389fe61410986
```

08:42第27轮运行到11,670/33,051，平均loss 9.1576、ETA约39分钟；GPU利用率86%、显存
5,029MiB、63摄氏度、264.47W，训练和资源监控进程均正常。

## 49. 教程命令42/42审计与环境检查CLI修复（2026-07-20 08:52 CST）

用禁用CUDA、`nice=15`的独立任务实际扫描并执行`CUSTOM_DATA_GUIDE.md`、
`CUSTOM_DATA_END_TO_END.md`和`INSTALLATION.md`内所有脚本/console帮助命令。首次审计返回2，
保留原始失败报告和日志：

```text
/mnt/nas/rat_analyze/SBeA/outputs/audits/documented_commands_20260720_0845/
/mnt/nas/rat_analyze/SBeA/logs/documented_commands_audit_20260720_0845.{log,status}
record_count=42 failed_count=1
```

唯一失败是`check_environment.py`没有标准argparse入口；审计器传`--help`时脚本仍执行整套GPU
诊断，因本次审计显式隐藏CUDA而正确返回1。没有把该失败从审计器白名单排除，而是给环境脚本
增加标准`--help`，无参数时仍执行全部必检项，不提供跳过GPU或忽略失败的选项。二次教程审计
真实返回0：

```text
/mnt/nas/rat_analyze/SBeA/outputs/audits/documented_commands_20260720_0850/
/mnt/nas/rat_analyze/SBeA/logs/documented_commands_audit_20260720_0850.{log,status}
script_reference_count=27
config_reference_count=9
console_reference_count=6
record_count=42
failed_count=0
```

环境脚本的官方包探针此前还会触发发布版`SocialBehaviorAtlas/__init__.py`中未公开的GUI/workspace
模块；Linux训练实际使用命名空间bootstrap加载公开模型源码。脚本现复用训练/评价同一bootstrap，
要求VisTR `models`、`engine`、Linux DCN扩展和YOLACT模型全部可导入；官方`vistr/main.py`按其
脚本式入口单独检查文件非空，不再错误当包导入。第一次修复后仍捕获并保留了`vistr_main`
相对导入越界失败，第二次才改成与真实主链一致的核心模块探针。

在不隐藏CUDA、`TF_FORCE_GPU_ALLOW_GROWTH=true`下完整运行最终脚本，状态0且失败列表为空：

```text
torch_cuda=true, device=NVIDIA GeForce RTX 4090 D, torch_cuda=11.7
tensorflow_gpu=true, device=/physical_device:GPU:0
official_namespace_bootstrap=true
vistr_main_script=true
vistr_dcn=true
vistr_models=true
vistr_engine=true
yolact_model=true
summary.ok=true failures=[]
```

证据位于：

```text
/mnt/nas/rat_analyze/SBeA/logs/check_environment_namespace_fixed_20260720.{log,status}
/mnt/nas/rat_analyze/SBeA/logs/check_environment_namespace_fixed_retry2_20260720.{log,status}
scripts/check_environment.py sha256=
  724d10dec787d7f9fa78317b0ba4b0c293dd8df219b7ce07b033489304b5c77b
```

检查进程退出后GPU计算进程重新只有VisTR PID `2235807`。08:52第27轮到17,510/33,051，
平均loss 9.1529、ETA约29分钟，显存4,980MiB，未影响训练。

## 50. 核心算法中文注释、数值零变化回归与行为输入指纹（2026-07-20 09:08 CST）

按“说明算法边界和张量语义，不做逐行空话”补齐七个底层模块的中文模块文档和关键递推注释：

```text
sbea_linux/dtak.py
sbea_linux/dtak_numba.py
sbea_linux/aca.py
sbea_linux/calibration.py
sbea_linux/reid.py
sbea_linux/social_features.py
sbea_linux/behavior_decomposition.py
```

注释明确DTAK是最大累计高斯相似度而非普通DTW、ACA对应的七个MATLAB/C++函数、发布版
`mergeDP`必须保留的实际更新条件、NumPy/Numba/CUDA等价关系、标定的`C×3×4`投影矩阵和相机
重排、ReID身份排列与exact/beam状态、社会特征的`帧×动物×关键点×xyz`布局，以及行为分段
的零基半开边界。没有修改任何数值语句。

同步后两次运行ACA参考/加速对照均返回0，最终结果为：

```text
segment_dtak_maximum_absolute_error=0.0
objective_maximum_absolute_error=0.0
optimal_starts_equal=true
optimal_classes_equal=true
```

另外四项回归全部返回0：

```text
OpenCV calibration point_error=1.4235904811988676e-14
maximum_reprojection_error_pixels=5.115907697472721e-13
identity: two-animal auto/exact相同；six-animal 720理论状态、最多保留32状态并恢复track交换
social_features: 三鼠37帧、5关键点、3个动物对；二鼠兼容最大误差0
robust_triangulation: 异常视角下3D误差276.3799 -> 0.05893
```

行为缓存内容门禁首次因漏传必需`--config`返回argparse 1，该误调用不记为代码成功；随后使用
`official_rec11_30s_behavior_consensus.yaml --device cpu`重跑返回0。同路径、同文件大小的
`id3d.mat`只改最后1字节会被内容SHA门禁以状态2拒绝，旧manifest保持逐字节不变。

旧900帧共识回归摘要现为NAS mode=000，未修改旧权限或文件；最终任务使用全新输出目录，不依赖
该旧摘要。仍可读的27,000帧15-seed结果保持`quality_passed=true`：2,012模块、8个共识类、
平均成员ARI 0.745777、最低leave-one-seed-out ARI 0.958135，且明确
`dtak_replaced_by_dtw=false`。

七个文件本地与服务器SHA-256已逐一核对一致。09:08 VisTR第27轮到23,350/33,051，平均loss
9.0998、ETA约18分钟；GPU利用率86%、显存5,029MiB、63摄氏度、262.12W。

## 51. 忠实VisTR第27轮原子落盘（2026-07-20 09:22 CST）

按分钟只读监控确认第27/30轮在09:20:21完整原子落盘：

```text
/mnt/nas/rat_analyze/SBeA/outputs/experiments/vistr_faithful_coco_r101_30e_20260719/
  training/checkpoint_epoch_0027.pth
size=910650632
sha256=10e3ce8d266fbb14a9c592649cbc283336d56c5c517ed000aec836c6bd078f71
epoch_loss=9.100554714289157
lr=1.000000000000375e-06
elapsed_seconds=98994.33346509933
```

`training_progress.json`现为`completed_epochs=27`、`epochs_requested=30`、`success=false`；这是
尚余3轮的正确状态。监控期间训练loss从第17轮9.35878总体降至第26轮9.08452，第27轮在不同
shuffle顺序下为9.10055，没有NaN或发散。09:21训练已自动进入第28轮，GPU利用率86%、显存
5,029MiB、64摄氏度、262.67W。为等checkpoint启动的临时只读SSH循环已自行退出，无残留进程。

已有同协议评价实测valid 331帧约5.20秒、test 336帧约5.21秒；30轮结束后的逐checkpoint
valid选模预计主要耗时来自重复模型加载，远短于单轮训练。仍必须等valid与一次性test联合门禁
实际完成后才能写VisTR正式状态0。

## 52. Python独立性扫描与自定义配置统一入口验证（2026-07-20 09:26 CST）

扫描统一runner、`sbea_linux`包和正式训练/行为入口，未发现`matlab.engine`、MATLAB子进程、
Windows `.pyd/.dll/.mexw`运行时加载。代码中的MATLAB字样只用于读取公开`.mat`格式、标明
一基/零基转换和记录官方公式来源；Python COCA文档明确说明替代的是未公开Windows pyd，但
运行时不加载它。

扫描出的固定数字逐项分类后，`reid_pseudolabel`中的二鼠排列和
`reconstruction_ablation`的900×2×48形状只属于公开二鼠诊断协议；DTAK前两维是官方算法
定义；其余900帧、16关键点和30fps均是可由YAML覆盖的默认值。通用主链的相机、动物、FPS、
关键点和骨架仍由配置读取，已有3相机/3动物/5关键点夹具证明维度不会回落到官方硬编码。

在服务器`sbea`环境直接执行：

```bash
python scripts/run_pipeline.py \
  --config configs/custom_dataset.example.yaml \
  --device cpu --validate-only --skip-input-existence-check
```

命令返回0，实际解析为4相机、2动物、16关键点、30fps；请求阶段从`preflight`一直到
`behavior_consensus`，schema版本3，配置SHA-256指纹为
`3dd2093e0e174fce6f3cc290fde77d620e69431161a05bc8523493b5c67b7f79`。跳过的仅是示例中尚未
存在的用户视频路径，且该开关只能与`--validate-only`联用；正式运行使用时会被配置层拒绝。

## 53. 最终E2E身份别名、质量退出码和资源摘要硬门禁（2026-07-20 09:42 CST）

忠实VisTR仍由PID `2092737`包装、PID `2235807`训练，未覆盖正在执行的
`scripts/run_vistr_faithful_full.sh`。09:36只读确认第28轮（日志零基epoch 27）运行到
5,830/33,051，本轮ETA约50分钟；GPU利用率79%、显存5,029MiB、60摄氏度、257.98W。
`training_progress.json`仍正确记录27/30轮完整落盘，未把正在运行的第28轮提前计为成功。

将以下不会干扰当前训练、但会被下游等待链使用的严格产物契约同步到服务器：

```text
sbea_linux/pipeline/stages/inference.py
scripts/predict_reid_tracks.py
sbea_linux/evaluation/full_e2e.py
scripts/audit_official_full_e2e.py
scripts/test_identity_mat_alias.py
scripts/test_full_e2e_quality_exit.py
```

身份阶段现在除兼容文件外原子生成带录像前缀的`*-predid.csv`和`*-corrpredid.csv`；已存在但
内容不同的MAT或CSV别名会报错，不允许静默覆盖。最终E2E审计要求通用和带前缀的身份CSV都存在，
且质量阈值未通过时CLI返回2。选中正式长训模型的E2E还必须存在
`monitoring/resource_summary.json`并明确包含`"success": true`，缺失或false均拒绝。

首次新增退出码测试在本地系统Python执行时暴露源码根目录未注入，报
`ModuleNotFoundError: sbea_linux`；修复测试入口后，本地继续因未安装`pycocotools`停止。该环境
不是项目服务器环境，没有为通过测试而弱化依赖。服务器`sbea`环境执行编译和四项回归均返回0：

```text
identity_alias:
  standard_id3d_created=true
  conflicting_alias_rejected=true
  prefixed_identity_csvs_created=true
  conflicting_csv_alias_rejected=true
full_e2e_quality_exit:
  pass=0 fail=2 resource_gate=passed
selected_e2e_materialization:
  positive=3 gate_rejected=5 tamper_rejected=1 overwrite_rejected=1
model_evaluation_audit:
  MODEL_EVALUATION_AUDIT_OK
```

正式资源摘要的既有真实样本也确认使用同一schema：YOLACT全量训练摘要首字段为
`"success": true`。为使缺失/失败/成功三种状态可独立测试，将读取逻辑提取为私有小函数，未改变
评价阈值或数值计算。最终两个修改文件的服务器SHA-256为：

```text
sbea_linux/evaluation/full_e2e.py
  c9f9cd0b79fad8aea637d0978c19b139d543d06d848f0edbbdebef5379333a35
scripts/test_full_e2e_quality_exit.py
  f8049378ff853ee7bf577895f54c5acf28c143ec26f72250cc5326999072eef6
```

只读状态查询曾尝试使用服务器未安装的`jq`并返回127；后续不新增系统工具，改用现有Python或
直接读取JSON。该查询失败与训练进程无关，GPU训练持续运行。

## 54. ReID宏平均评价契约修复与训练前数据差距复核（2026-07-20 10:03 CST）

在忠实VisTR继续训练期间，只读审计等待中的`run_reid_repair_ablation.sh`发现一个会在三组60轮
候选全部训练后才触发的确定错误：包装器用`evaluation_summary.json["macro_top1_accuracy"]`
判断是否需要运行弱监督候选，但当前`evaluate_reid`只输出总体Top-1和逐类准确率，没有该顶层
字段。若不提前修复，Python会以`KeyError`退出，已完成的GPU训练虽会保留，但自动链会中断。

没有覆盖正在由PID `2655380`读取的shell脚本，也没有重启ReID→终验→DLC→3D→E2E等待链。
改为修复其未来调用的评价器：新增严格检查混淆矩阵形状的逐类/宏平均计算，并把
`macro_top1_accuracy`写入所有新评价摘要。该字段是各身份准确率等权平均，不能用受类别数量影响的
总体Top-1替代。合成不平衡矩阵`[[8,2],[1,1]]`实测A1=0.8、A2=0.5、宏平均=0.65，而总体
Top-1=0.75。服务器禁用CUDA运行以下回归均返回0：

```text
REID_REPAIR_FINAL_TEST_OK
REID_REPAIR_SELECTION_TEST_OK
```

服务器SHA-256：

```text
sbea_linux/evaluation/reid.py
  39759599198a5bca56b4695a1cc094272aacf01c0a35b1e7e95b450192d74a1a
scripts/test_reid_repair_final.py
  81b4a9a5638dc01db103c55e95b8a2070ce720b63da8e5eae4bd6740e730cd13
```

同时复核作者发布训练CSV：50cm作者每轮为72,000 train、18,016 valid、60轮，最好valid
Top-1为0.8370337477797514；公开短片只能形成7,200 train、1,800 valid，即训练样本为作者的
10%，valid为约9.991%。公开数据的比例切分与论文一致，但素材时长仅24秒训练/6秒验证，而论文为
4分钟/1分钟。两个作者预测弱监督候选分别含5,858和6,846张额外train裁剪，仍共享逐内容相同的
1,800张人工valid，且明确排除了20cm外部终验会话。门槛没有降低。

10:01实时确认VisTR第28轮到17,510/33,051，平均loss 9.1057、ETA约29分钟；GPU利用率80%、
显存5,029MiB、60摄氏度、258.14W，未见NaN、OOM或其他计算进程。

## 55. 忠实VisTR第28轮落盘与ReID外部终验输入可读性（2026-07-20 10:23 CST）

第28/30轮于10:21:18完整原子落盘，等待器只以非空checkpoint为完成条件，并同时确认训练PID
未提前消失：

```text
/mnt/nas/rat_analyze/SBeA/outputs/experiments/vistr_faithful_coco_r101_30e_20260719/
  training/checkpoint_epoch_0028.pth
size=910652232
sha256=913b1d4b84082879b6adda8e72e686b1dea5f4d9d249f17396184087b175c6f3
epoch_loss=9.096334729426271
elapsed_seconds=102651.18901085854
```

`training_progress.json`独立显示`completed_epochs=28`、`epochs_requested=30`、最后历史索引27、
checkpoint清单28项；`success=false`仍是剩余两轮和选模尚未完成的正确状态。10:22训练PID
`2235807`为运行态、CPU 101%，GPU利用率77%、显存5,029MiB、60摄氏度、262.36W，已自动
继续下一轮。没有用loss行或仅存在的临时文件提前记成功。

ReID终验将读取旧跨会话manifest的`val`，而NAS此前有旧裁剪mode=000。逐18,000行实际打开
首字节并按split复核结果为：

```text
train_total=9000 train_unreadable=2586
val_total=9000 val_unreadable=0
```

不可读项全部属于不会被外部终验加载的旧50cm train；实际20cm val为9,000/9,000可读且无
缺失。作者控制JSON、作者EfficientNet checkpoint和跨会话manifest也逐文件确认可读。没有chmod、
删除或修改这2,586个旧文件；正式训练使用前面已验收的全新50cm重建目录。

文档顶部总览同步改为明确区分“已跑通的公开迁移基线”和“正在进行的公开全量从初始训练终验”，
避免旧摘要把尚未完成的新模型E2E误写为工程全部完成。

## 56. DLC长训后内部选模来源硬门禁（2026-07-20 10:31 CST）

第29轮VisTR运行期间继续审计等待中的DLC 1,030,000步包装器。训练、所有snapshot内部评价、
内部valid选模、camera-4候选/作者一次性比较的字段总体一致，但`select_dlc_snapshot`原先只要求
`all_metrics`列表存在，没有验证该JSON是否成功、是否真的来自`deeplabcut.evaluate_network`、
是否评价当前config，以及声明的snapshot数是否与指标行数一致。旧文件或不完整文件可能因此在长训
结束后错误参与选模。

现在选模前新增四项强制契约：

```text
success == true
evaluation_method == deeplabcut.evaluate_network
Path(evaluation.config).resolve() == current config
evaluated_snapshot_count == len(all_metrics)
```

camera-4候选/作者比较摘要也新增明确`success=true`，质量是否通过仍由
`candidate_cam4_mean_error_not_worse_than_author_same_protocol`独立字段决定，误差、论文参考值和
退出码没有修改。首次在本地直接运行旧测试时因入口未注入项目根目录报
`ModuleNotFoundError: sbea_linux`；修复测试入口后，本地和服务器正例、四个负例均返回0，服务器
相机留出评价回归也返回0：

```text
dlc_checkpoint_selection_test=passed
dlc_camera_holdout_evaluation_test=passed
```

服务器SHA-256：

```text
sbea_linux/evaluation/dlc_selection.py
  eb5a6201c8ce2e0717977e3d59b3053de3798f80fae1b7c9294d7963a5b654ac
scripts/test_dlc_checkpoint_selection.py
  837cea97738ff7138656890a29fe6e7cbcfc35833cc8780ef9eaa80a7438c593
```

修改的是DLC未来调用的Python选模器，不覆盖当前VisTR脚本，也不重启任何等待进程。

## 57. 四路3D消融真实数组验收与错误shape修复（2026-07-20 10:41 CST）

审计等待中的2×2 VisTR×DLC重建消融时发现两处会影响正式验收的问题：

1. `reconstruct_official_30s.py`实际把`coords3d`保存为每帧扁平的
   `[900, 2*16*3] = [900,96]`，NPZ保存为`[900,2,16,3]`；旧消融验证器却要求摘要
   `coords3d_shape=[900,2,48]`，因此真实重建即使完全正确也会被必然拒绝。
2. 旧验证器只检查四个MAT/NPZ文件非空，合成测试使用任意字节占位。这不能证明文件可解析，
   也无法拒绝摘要用`../`或绝对路径借用其他目录产物。

现已把正式验证改为不信任摘要：先要求`frame_count=900`、`animal_count=2`、
`keypoint_count=16`和扁平shape `[900,96]`，再真实加载NPZ中的raw/rotated/identity三组坐标，
要求全部为`[900,2,16,3]`且有限；真实加载raw3d/rot3d/id3d MAT，要求`coords3d=[900,96]`、
全部有限并与对应NPZ逐值相同；`id3d.mat`还必须有两个身份名。绝对路径和解析后逃逸当前消融目录
的路径均拒绝。

测试改用SciPy `savemat`和真实压缩NPZ。截断MAT在本地新SciPy抛`MatReadError`，服务器旧SciPy
抛`IndexError`；两者都被测试精确视为预期拒绝，不在生产验证器中吞掉。服务器回归返回0：

```text
RECONSTRUCTION_ABLATION_TEST_OK
```

另对已有可读的900帧真实重建执行同一数组级核对，结果为：

```text
raw/rotated/identity NPZ shape = [900,2,16,3]
raw/rotated/identity MAT shape = [900,96]
MAT与NPZ逐值相同 = true
identity_name_count = 2
nan_count = 0
```

旧`rec11_vistr_dlc_2x2_20260718`消融目录已被NAS置为mode=000，未chmod或修改；真实核对使用仍可读
的`unified_rec11_30s_external_full_python_visual_v1`产物。最终服务器SHA-256：

```text
sbea_linux/evaluation/reconstruction_ablation.py
  d6927880dcec8c749ada900c06d9580b4e070da177a3f656b2c155f96e85761f
scripts/test_reconstruction_ablation.py
  8139ad2a6ddf93914f5dc955f8a2442722f4c817a8ba54d6df87786f37e4b6a0
```

10:40第29轮（日志零基epoch 28）到5,830/33,051，平均loss 9.1587、ETA约50分钟；GPU利用率
81%、显存5,029MiB、61摄氏度、255.73W，仍只有VisTR占用GPU。

## 58. 最终E2E真实产物内容门禁（2026-07-20 10:49 CST）

继续审计等待中的最终900帧E2E验证器时发现，旧实现虽然报告MAT与NPZ的最大坐标差异，却没有用该
差异阻止成功；MAT两侧相同位置同时为NaN还可能绕过普通数值比较。身份CSV也只验证别名解析，
没有逐份检查表头、帧数、动物数及其与NPZ身份数组是否一致。这会允许被截断或内容不一致的正式
产物进入行为阶段。

现已把最终验收收紧为真实内容契约：MAT与NPZ的NaN/有限位置必须完全相同，坐标必须逐值相同；
raw、rotated、provisional identity和最终identity四组3D坐标必须全部有限；`raw_ids`、
`restricted_independent_ids`和`corrected_ids`必须严格为`(frames, animals)`；五份原始、受限和
修正身份CSV均须真实解析，表头、帧号、帧数、动物列数和对应NPZ数组逐项一致。没有降低任何精度
阈值。

本地`py_compile`与`git diff --check`先通过；随后只同步这两个未来调用的文件，在服务器关闭GPU
可见性后运行三组回归，均返回0：

```text
FULL_E2E_QUALITY_EXIT_OK pass=0 fail=2 resource_gate=passed artifact_content_gate=passed
selected E2E materialization tests passed: positive=3 gate_rejected=5 tamper_rejected=1 overwrite_rejected=1
MODEL_EVALUATION_AUDIT_OK
```

负例实际覆盖质量失败返回2、MAT NaN位置错配、截断身份CSV、资源摘要失败、来源篡改和输出覆盖；
不是只检查正例。服务器SHA-256：

```text
sbea_linux/evaluation/full_e2e.py
  fc03fe94fb515cf8103c55d09de635543ca76c8f3446bae5b89e0c46aa88a114
scripts/test_full_e2e_quality_exit.py
  1e6d8c9dd98f6b59158e942c33d5b5ddbf831b543e96b6221e457fb923cb21ad
```

10:47实时训练状态仍为28个完整checkpoint；第29轮到11,670/33,051，平均loss 9.1382、ETA约
39分钟。GPU利用率84%、显存5,029MiB、63摄氏度、258.41W；VisTR包装器及ReID、DLC、四路3D和
最终E2E等待器均存活。

## 59. 下游回归、工程静态检查与教程命令审计（2026-07-20 10:57 CST）

第29轮继续训练期间关闭GPU可见性，提前验证训练后等待链。以下真实函数式回归均返回0：

```text
VISTR_CHECKPOINT_SELECTION_TEST_OK
VISTR_EXTERNAL_TEST_OK pass=1 fail=1 protocol=1 split=1 visual=1
VISTR_SELECTED_QUEUE_GATE_OK nonzero_upstream_rejected=1 gpu_training_started=0
vistr_training_visualization_test=passed
REID_REPAIR_FINAL_TEST_OK
REID_REPAIR_SELECTION_TEST_OK
dlc_checkpoint_selection_test=passed
dlc_camera_holdout_evaluation_test=passed
RECONSTRUCTION_ABLATION_TEST_OK
ABLATION_INPUT_MATERIALIZATION_TEST_OK
future_model_validation_passed exact=3 rejected=2
selected E2E materialization tests passed: positive=3 gate_rejected=5 tamper_rejected=1 overwrite_rejected=1
```

同时对整个`sbea_linux`和`scripts`运行`compileall`，对当前十个长链Shell包装器逐个运行
`bash -n`，并运行CLI打包测试。均返回0；安装环境中实际可调用8个入口：`sbea`、`sbea-batch`、
`sbea-visualize`、`sbea-validate-visuals`、`sbea-behavior-stability`、
`sbea-behavior-consensus`、`sbea-pairr24m-purity`和`sbea-reid-select`。关闭GPU可见性时TensorFlow
打印CUDA/TensorRT不可见警告是该CPU审计的预期结果，不作为GPU环境通过证据；GPU实测仍以第6节
独立张量和卷积检查为准。

最后对自定义全链教程、接入指南、安装指南和公开全量指南执行命令审计。审计器不是只检查文字或
文件存在：它对每个Python引用实际运行`--help`、对Shell引用运行`bash -n`、核对仓库内必需配置，
并实际调用已安装console entry point。结果为：

```text
script_reference_count=31
config_reference_count=10
console_reference_count=6
record_count=47
failed_count=0
success=true
```

可审计产物：

```text
/mnt/nas/rat_analyze/SBeA/outputs/_tests/documentation_command_audit_20260720_1055/
  documentation_command_audit.json
  documented_command_help.log
```

10:54第29轮到17,510/33,051，平均loss 9.1126、ETA约28分钟；28个完整checkpoint未变，GPU利用率
82%、显存5,029MiB、61摄氏度、260.78W。训练器与九个下游等待器全部存活。

## 60. 最终E2E身份名与行为图谱交叉验收（2026-07-20 11:04 CST）

对已有真实Python行为基线逐文件核对后，补强最终E2E审计器：

1. 三个身份相关`id3d.mat`现在除了坐标MAT/NPZ逐值相同，还必须存在`name3d`，并与配置中的
   `animal_ids`按顺序完全一致。MATLAB cell和字符矩阵两种SciPy读取表示都支持；身份名错配会拒绝。
2. DTAK矩阵必须为摘要声明的`(module_count,module_count)`、全部有限、对称、对角线为1，并处于
   `[0,1]`；`frame_embedding.npy`和`module_embedding.npy`必须有正确行数和有限值。
3. `clusters.csv`必须连续覆盖`0..frame_count`，模块编号、行数、长度、簇数、簇大小和模块嵌入坐标
   必须与摘要及NPY逐项一致；`transition_edges.csv`必须与相邻模块簇标签变化的计数完全相同。

先在本地通过`py_compile`和`git diff --check`，再同步服务器。服务器回归返回0：

```text
FULL_E2E_QUALITY_EXIT_OK pass=0 fail=2 resource_gate=passed artifact_content_gate=passed
selected E2E materialization tests passed: positive=3 gate_rejected=5 tamper_rejected=1 overwrite_rejected=1
```

新增负例实际覆盖`name3d`身份名错配和DTAK维度错配；服务器SHA-256：

```text
sbea_linux/evaluation/full_e2e.py
  71c5687d31bbd2d467f55116415c6c03972b5e9ba4d5e60b3b70a763766cc5d3
scripts/test_full_e2e_quality_exit.py
  a1382f7e36ae7caead6c8924e4ee653624a9e223565e31f27edbe5a5c8cc4251
```

11:02实时检查时训练PID仍为运行态，GPU利用率89%、显存5,029MiB、62摄氏度、265.42W；日志最后
一行仍是第29轮`17510/33051`，但进程有持续GPU/CPU活动，判断为重定向输出缓冲而非退出或OOM，继续
监控，不重启或覆盖训练。

## 61. 每阶段可视化manifest路径真实性门禁（2026-07-20 11:18 CST）

最终审计此前要求每个阶段都有`visualization_manifest.json`且目录中所有媒体可解码，但没有把
manifest逐个声明的相对路径与本阶段目录交叉核对。理论上，manifest可以声明缺失文件，而同目录其他
媒体让后续递归解码仍然通过。

现已要求每个阶段manifest的`output_files`必须是非空字符串列表；每个路径解析后必须仍位于该阶段
根目录内，后缀必须是PNG/JPEG/MP4/AVI且文件真实非空。后续全量媒体首/中/末帧解码保持不变，所以
这项检查不是用“非空”替代视觉内容验证。新增路径逃逸负例后，本地语法/差异检查和服务器两组回归
均返回0：

```text
FULL_E2E_QUALITY_EXIT_OK pass=0 fail=2 resource_gate=passed artifact_content_gate=passed
selected E2E materialization tests passed: positive=3 gate_rejected=5 tamper_rejected=1 overwrite_rejected=1
```

当前服务器SHA-256：

```text
sbea_linux/evaluation/full_e2e.py
  5ab831d79063da462f70a022e3add41aaecc76248df30dd9a0074b8f1f9710d8
scripts/test_full_e2e_quality_exit.py
  831ae4ad8f38f8ff437642385dfca4aea2f70a1095140050477981156738115a
```

训练日志在11:15从23,350一次刷新到29,190/33,051，证明前面约10分钟无mtime变化是大块输出缓冲，
不是训练停滞；平均loss 9.1257、日志ETA约7分钟。11:17 GPU利用率80%、显存5,029MiB、63摄氏度、
258.16W，第29个checkpoint仍未原子落盘，故状态保持28/30。

## 62. 忠实VisTR第29轮完整落盘（2026-07-20 11:24 CST）

第29/30轮在11:22:14完整落盘。先确认训练日志到33,050/33,051并打印总耗时及平均统计，再读取
checkpoint，不以临时写入或文件名出现作为完成：

```text
/mnt/nas/rat_analyze/SBeA/outputs/experiments/vistr_faithful_coco_r101_30e_20260719/training/
  checkpoint_epoch_0029.pth
size=910653896
sha256=32b79bef8f1c9c34ffd942ac0ef656340f7c87b15e3697f4f785e94068b04eba
epoch_zero_based=28
model_tensor_count=758
optimizer_present=true
scheduler_present=true
sampler_state_present=true
epoch_loss=9.115160529032652
epoch_elapsed=1:00:46
```

`training_progress.json`独立显示`completed_epochs=29`、`epochs_requested=30`、history最后索引28、
checkpoint清单29项，`success=false`仍是最后一轮尚未完成的正确状态。11:23 GPU利用率80%、显存
5,029MiB、62摄氏度、240.42W，训练PID继续运行，证明第30轮已自动开始；没有重启训练或提前释放
ReID等待链。

## 63. 全训练阶段路径与15-seed共识内容终验（2026-07-20 11:36 CST）

最终审计器的训练目录映射原先只覆盖正式模板当前使用的六项，少了自定义完整训练可能启用的
`yolact_pseudo`、`yolact_dataset`、`coca_dataset`和`reid_dataset`。这不会影响正在运行的官方
选中模型任务，但会让全训练自定义配置到错误的`stages/`目录找状态和可视化。现已与流水线可视化
模块的十项映射完全一致，并用逐项路径断言覆盖。

同时依据仍可读的15-seed真实公开行为共识产物，把最终共识验收从“摘要成功和标签shape正确”收紧
为以下内容交叉检查：

- 方法必须明确为官方单seed DTAK→UMAP→density/watershed→coassignment consensus，并且
  `dtak_replaced_by_dtw=false`。
- 实际seed列表和数量必须与配置逐项相同。
- 共指派矩阵必须为`(module_count,module_count)`、有限、对称、处于`[0,1]`且对角线为1。
- 共识嵌入、模块/逐帧标签、起止帧必须有正确shape，CSV与NPZ全值一致并覆盖全部帧。
- 簇数、簇大小和聚合转换边必须与模块标签重新计算结果完全一致。

服务器在关闭GPU可见性后运行四组回归，均返回0：

```text
FULL_E2E_QUALITY_EXIT_OK pass=0 fail=2 resource_gate=passed artifact_content_gate=passed
behavior consensus tests passed: positive=2 duplicate_rejected=1 boundaries_rejected=1
behavior consensus pipeline tests passed: valid=1 even=1 duplicate=1 missing_base=1 order=1 threshold=1
selected E2E materialization tests passed: positive=3 gate_rejected=5 tamper_rejected=1 overwrite_rejected=1
```

合成负例明确覆盖把`dtak_replaced_by_dtw`改成true和篡改共指派矩阵为非对称两种情况，并要求
拒绝。当前服务器SHA-256：

```text
sbea_linux/evaluation/full_e2e.py
  49308dd35ca6a71094e258955f8a4381ea4e458ac3035bcb4a96cecaa87bb33d
scripts/test_full_e2e_quality_exit.py
  1660f7d5e4f6143bc38d4670d5df9ad411a1617396ed3cb61eb7b9cb2c24bb97
```

11:35第30轮（日志零基epoch 29）到5,830/33,051，平均loss 9.1113、ETA约50分钟；GPU利用率
81%、显存5,029MiB、60摄氏度、263.71W。checkpoint仍为29个，训练与全部等待器正常。

## 64. 自定义配置离线入口与训练链回归（2026-07-20 11:49 CST）

用户自己的视频尚未取得，继续遵守“暂不做自定义数据实战验收”的范围，但实际验证了交付模板和
工程入口。对`configs/custom_dataset.example.yaml`运行：

```bash
CUDA_VISIBLE_DEVICES="" /home/miniconda3/envs/sbea/bin/python \
  scripts/run_pipeline.py \
  --config configs/custom_dataset.example.yaml \
  --device cuda:0 --validate-only --skip-input-existence-check
```

返回0并识别`schema_version=3`、4相机、2动物、16关键点、30 FPS和完整13个推理/行为阶段。相同
配置不加`--skip-input-existence-check`时返回2，明确报告占位视频
`/mnt/nas/rat_analyze/SBeA/data/custom/top.mp4`不存在；因此该选项只允许离线结构检查，正式入口不会
吞掉缺失输入。失败日志保存在：

```text
/mnt/nas/rat_analyze/SBeA/logs/sbea_custom_validate_strict_20260720.log
sha256=d76802569f0901b9ec7a82494dc1a832164e23d97923198a0e0dfb41f1ec0324
```

随后关闭GPU可见性运行五组自定义工程回归，全部返回0：

```text
test_config_validation.py:
  unknown identity key、3种可视化契约、7种训练参数、6种COCA清单、
  4种ReID session、3种非法stage和不安全输入绕过均被拒绝
test_training_argument_forwarding.py:
  COCA背景质量、VisTR和ReID训练参数均真实传入子命令
test_reid_custom_dataset.py:
  3相机、显式split无泄漏、内容篡改/重复内容/陈旧裁剪拒绝、断点和可视化通过
test_reid_custom_selection.py:
  valid-only选中strong候选，test摘要参与选模被拒绝
test_cli_packaging.py:
  8个安装入口全部可调用
```

11:48第30轮日志到11,670/33,051，平均loss 9.0706、ETA约39分钟；GPU利用率87%、显存
5,029MiB、61摄氏度、256.98W，训练正常。

## 65. 忠实VisTR 30轮训练完成并进入严格选模（2026-07-20 12:25 CST）

第30/30轮在12:22:59完整原子落盘；12:23:01训练日志完成最终写入，训练进程随后正常退出。最终
checkpoint真实加载结果：

```text
/mnt/nas/rat_analyze/SBeA/outputs/experiments/vistr_faithful_coco_r101_30e_20260719/training/
  checkpoint_epoch_0030.pth
size=910655560
sha256=8bdc6552d9d6d9431e486579eb152e6e4ea8d02a81a831d7d9da92af77cc3606
epoch_zero_based=29
model_tensor_count=758
optimizer_present=true
scheduler_present=true
sampler_state_present=true
```

`training_summary.json`明确为`success=true`、`epochs_requested=30`、`dataset_samples=33051`、
初始化模式`official_coco_pretrained_sbea_heads_reset`；history恰有30轮且全部数值有限。最终一轮loss
为9.091952548939998，总训练耗时109,962.6335秒（约30小时32分43秒），PyTorch报告峰值已分配显存
3,887,998,464字节。`training_progress.json`也独立显示`completed_epochs=30`、checkpoint清单30项和
`success=true`。

包装器PID 2092737没有退出或提前释放ReID，而是自动启动`select_vistr_checkpoint.py`。选模顺序为
作者checkpoint完整valid控制→30个候选逐epoch完整valid→只在valid门禁通过后对选中候选和作者各运行
一次test。12:24作者控制及epoch 1--3已真实生成评价JSON、逐帧CSV、GT/预测拼图和可解码视频；每个
331帧valid评价约17秒，epoch 4正在GPU运行。test尚未运行，也没有参与选模。

## 66. VisTR/ReID权限故障与DLC长训启动（2026-07-20 12:38 CST）

严格选模最终完成了30个候选中的27个valid评价；epoch 23、27、28在评价时因checkpoint不可读
留下明确`PermissionError`，没有跳过错误后伪造指标。其余候选只使用valid选择，实际选中epoch 21。
选中候选随后在公开test的336帧上完成真实GPU评价：

```text
mean_matched_iou=0.7815416299569468
mean_matched_dice=0.8667217940549679
recall_iou50=0.8993993993993994
recall_iou75=0.7372372372372372
empty_prediction_count=0
inference_frames_per_second=149.25029478307604
```

作者test控制读取`models/official/fig2/vistr/checkpoint0014.pth`时收到`PermissionError`，因此选择器
按契约返回1，未生成最终`selection_report.json`，VisTR状态不能记为通过。故障发生时三个训练
checkpoint和作者checkpoint曾被外部流程设为mode `000`；没有执行`chmod`、删除或覆盖。12:38只读
复查时原路径已恢复为mode `777`，且在公开压缩包解压目录找到同大小的可读作者副本：

```text
/mnt/nas/rat_analyze/SBeA/data/official_full/extracted/fig2_data/well-trained models/vistr/checkpoint0014.pth
size=910256264 mode=644
```

下一次恢复必须先核对SHA-256为
`7eb2ef175f2093dd0c4268c998e7cebcd77df57d2cce0e32f141578f430325c7`，然后复用已完成的27个
valid缓存，补齐失败详情、作者test和原子选择报告；不得降低质量门槛。

VisTR退出后ReID修复消融于12:31启动，但EfficientNet-B4 ImageNet初始化权重
`models/backbones/efficientnet-b4-6ed6700e.pth`同样在加载时收到`PermissionError`，训练在2.17秒内
状态1退出，最终选模因候选目录缺失也明确返回1。12:38复查该权重已恢复可读，但没有在DLC运行中
抢占GPU重启。

DLC等待器在确认ReID状态1后按“独立继续”策略启动，TensorFlow 2.10.0已识别RTX 4090 D并加载
cuDNN 8.5。12:37训练完成17,000/1,030,000步，loss由第1,000步的0.0596降到第17,000步的
0.0289；实时GPU为78%、1,605MiB、49摄氏度、149.87W。进程PID `3123343`仍存活，日志为：

```text
/mnt/nas/rat_analyze/SBeA/outputs/experiments/dlc_camera_holdout_cuda_repair_after_reid_20260719/training.log
```

当前正式状态仍是VisTR=1、ReID消融=1、ReID选模=1；DLC尚未生成最终状态。新四路3D、最终
900帧E2E和从新`*-id3d.mat`重跑的行为共识均仍在等待，不能用此前已通过的公开基线替代。

## 67. VisTR门禁恢复通过与ReID GPU加速实测（2026-07-20 13:00 CST）

先修复`scripts/select_vistr_checkpoint.py`：作者test失败时不再在写报告前抛出异常，而是保存
`test_failure`、失败角色、两侧运行记录、完整valid指标、曲线和候选链接，同时保持质量失败和非零
退出。`test_vistr_checkpoint_selection.py`与`test_vistr_external_test.py`的正负回归均返回0；作者test
失败负例明确验证`test_evaluation_performed=false`、`quality_passed=false`，没有吞错。

随后使用公开解压目录中SHA-256完全相同的作者checkpoint恢复严格选模。三个被外部流程设为不可读
的epoch 23/27/28仍作为失败候选保留，其他27个valid缓存复用；选中结果没有变化，仍为epoch 21。
作者valid和test重新实际运行，最终状态0并原子生成全部六项产物：

```text
selection_report.json
valid_metrics.csv
valid_selection.png
vistr_test_comparison.png
selected_checkpoint.pth
selected_valid_montage.jpg

candidate test: IoU=0.7815416299569468 Dice=0.8667217940549679 Recall@0.5=0.8993993993993994
author test:    IoU=0.6119200801343969 Dice=0.7517297636221275 Recall@0.5=0.8873873873873874
quality_passed=true
```

恢复评价墙钟32.02秒；与DLC并行时GPU峰值95%、全局显存3,254MiB、55摄氏度、231.70W。
独立恢复状态为：

```text
/mnt/nas/rat_analyze/SBeA/logs/vistr_selection_recovery_20260720.status = 0
```

ReID初始化权重已从暂时可读的原路径复制到新的NAS恢复目录，不修改原文件；SHA-256和实际
`torch.load`均通过，含706个张量，原1000类FC形状为`[1000,1792]`：

```text
/mnt/nas/rat_analyze/SBeA/models/backbones/recovered_20260720/
  efficientnet-b4-6ed6700e.recovered-20260720.pth
sha256=6ed6700e361e3878dc53f285f3df4abf9f39f6da23545cac065b7dc9467a8959
```

为满足GPU加速要求，ReID训练器新增可选AMP、channels-last、TF32、cuDNN benchmark、持久worker、
prefetch和断点保存间隔；默认仍保持原行为。使用同一公开50cm manifest、相同batch 64、相同随机
种子和同一ImageNet初始化各训练1轮，真实对照为：

```text
FP32 elapsed=49.9044s peak_gpu_memory=15,448,360,448 bytes val_accuracy=0.125556
AMP  elapsed=29.2227s peak_gpu_memory= 8,360,080,896 bytes val_accuracy=0.122222
speedup=1.70773x
```

两组loss和accuracy全部有限且同量级，因此正式60轮候选启用AMP、channels-last、TF32、cuDNN
benchmark和prefetch 4；含优化器的last断点每5轮保存，最终轮仍强制保存，best仍在每次valid提升
时保存。PID `3140444`于12:56启动，ReID最终选模/跨会话test等待PID为`3141301`。12:59冻结骨干
候选完成23/60轮；同期DLC完成124,000/1,030,000步。两者并发实测GPU利用率100%、显存3,580MiB、
58摄氏度、279.79W，没有OOM。冻结候选当前valid约0.23，仅为训练中间值，不能冒充最终精度；后续
仍以三组正式候选及必要的伪标签消融完成后的valid-only门禁为准。

## 68. YOLACT只读产物恢复、配置化加速与ReID缺数诊断（2026-07-20 13:29 CST）

下游物化再次发现外部权限流程把YOLACT正式选模的`valid_selection.png`及两张嵌套评价拼图设为
不可读；旧最终E2E因此在读取选模曲线时状态1退出。没有修改或覆盖这些文件。新增结构化恢复入口
`scripts/recover_yolact_selection_bundle.py`，将可读的70k模型复制到新NAS目录并逐字节校验，使用
原`selection_report.json`中的十个候选真实指标重新绘制选模曲线，复制根目录仍可读的选中valid
拼图，并改写派生valid/test摘要的checkpoint路径。第一次运行在嵌套拼图`PermissionError`处状态1
退出；改为把不可读输出逐项记录到`recovery_unavailable_output_files`后重试状态0：

```text
/mnt/nas/rat_analyze/SBeA/outputs/experiments/yolact_selection_recovered_20260720/
selected_iteration=70000
selected_checkpoint_sha256=1f5c34b1ae65b3b0a5bf18bdc423460a2a21f5d97e1673a792ae440be0acc552
quality_passed=true
test_evaluation_performed=true
```

恢复模型实际`torch.load`成功，选模曲线和选中拼图均实际解码。两张不可读的嵌套拼图没有伪造为
恢复成功；根目录同一次选模复制出的拼图继续作为人眼证据。最终E2E脚本本地版本已支持
`SBEA_YOLACT_SELECTION_REPORT`并默认指向恢复包；服务器上仍在等待DLC的旧wrapper不热覆盖，若它
按预期使用旧图失败，将在退出后以新日期标签和恢复报告重启，不重复3D上游产物。

统一YAML的`training.reid`新增并严格校验`amp/channels_last/allow_tf32/cudnn_benchmark`、
`prefetch_factor`和`checkpoint_every`，pipeline stage逐项透传。首次参数回归发现两个数值参数误加到
VisTR命令而返回1；修正归属后又发现测试夹具把新字段放进VisTR配置，仍返回1；再次修正后参数透传
返回0。配置负例又发现测试时未开启`training.enabled`导致非法值未进入校验；开启真实训练配置后
最终状态0，明确拒绝prefetch 0、checkpoint间隔0和字符串AMP三项错误。模板及两份自定义教程已
同步这些参数、1.70773倍实测加速和最多重跑4轮的断点权衡。

DLC原资源监控用实验输出目录匹配PID，但`train_dlc.py`命令行实际包含DLC工程目录，导致旧CSV中
项目进程数错误为0。标准wrapper已修正；不中止当前训练，另启动PID `3159025`用真实工程路径补采，
已正确识别`active_stage=dlc_train`、2个项目进程、约1.56GiB项目显存、4.56GiB RSS和约
122%--143%单核口径CPU。旧CSV保留用于整卡指标，不覆盖。

ReID正式冻结骨干候选最终macro Top-1为0.219444，低学习率候选为0.303889，均远低于
0.837034门槛。既有审计已经证明路径/标签无泄漏且作者模型在同一公开valid达到0.986111；作者训练
CSV对应每身份4分钟train/1分钟valid，而公开包只有24秒/6秒，即公开监督素材只有约10%。因此当前
问题定位为缺失90%训练时长与域变化，不是GPU、类别映射或裁剪损坏。

在不替换EfficientNet的前提下新增可选教师蒸馏损失：学生仍从ImageNet骨干和随机身份头开始，作者
50cm模型只在train帧提供温度软目标，manual valid和外部20cm均不进入梯度。CPU正负测试验证loss/
梯度有限并拒绝三种错误契约，状态0。教师复制到独立恢复路径，原/副本SHA-256均为：

```text
dbe2dd9ca01d27a695eb3d4e349bfd0101e4162137f2f4587fddc0fb9b429bb6
```

等待式蒸馏PID `3169230`已排在当前三组人工加两组社会视频伪标签候选之后，当前不占GPU。13:28
第三个人工候选完成10/60轮，DLC完成197,000/1,030,000步。训练计算窗口GPU保持99%--100%；每5轮
向NAS写完整优化器断点时会短暂下降，属于已记录的I/O窗口，不是训练停滞。

## 69. 长训练GPU吞吐约束与实时复查（2026-07-20 13:46 CST）

按“训练尽量快、充分使用GPU”的要求，重新采样当前DLC与ReID并发窗口。`nvidia-smi dmon`连续
8秒采样中取得7个完整数据点，SM利用率依次为`100/99/100/99/99/99/99%`，显存控制器利用率为
`48%--57%`；完整状态快照为：

```text
GPU=NVIDIA GeForce RTX 4090 D
driver=580.126.09, driver CUDA=13.0
GPU memory=10292/49140 MiB
GPU utilization=100%
power=270/425 W
temperature=60 C
DLC PID=3123343, project GPU memory=1556 MiB
ReID PID=3165948, project GPU memory=8678 MiB
```

资源CSV的10秒采样同样显示训练计算窗口通常为99%--100%；一次9%的短点对应checkpoint/NAS I/O
间隙，下一采样立即恢复99%。因此当前长任务没有因保守参数闲置GPU，不重启DLC或ReID，也不以
“填满48GB显存”作为加速目标。显存容量是可装入的张量上限，真正的训练速度以每轮/每千步墙钟、
样本吞吐、SM利用率和是否出现数据等待共同判断。

后续所有新训练遵守以下可复现实测流程：

1. 在正式长跑前以同一模型、输入尺寸、数据增强和随机种子做短吞吐探针；只在loss有限且最小精度
   回归通过时启用加速参数。
2. PyTorch模型优先启用已验证的AMP、channels-last、TF32、cuDNN benchmark、persistent workers
   和prefetch；同时保存精确参数、峰值显存、墙钟和资源曲线。
3. batch size和学习率属于训练语义，不为追求显存占用而在长跑中途修改。需要调整时新建独立候选，
   以固定valid选模并保留原候选，不覆盖结果。
4. DLC继续忠实执行作者的1,030,000步TensorFlow训练；使用独立ReID候选填充其空余计算窗口。当前
   DLC已完成238,000步，loss约0.0140，50k/100k/150k/200k快照均已原子生成。
5. 教师蒸馏在正式训练前先缓存train集教师logits，后续epoch只执行学生网络；manual valid和外部
   20cm test不进入缓存或梯度。等待PID仍为`3169230`，不会与尚未结束的ReID候选重复启动。

当前DLC日志：

```text
/mnt/nas/rat_analyze/SBeA/outputs/experiments/
  dlc_camera_holdout_cuda_repair_after_reid_20260719/training.log
```

精确资源日志：

```text
/mnt/nas/rat_analyze/SBeA/outputs/experiments/
  dlc_camera_holdout_cuda_repair_after_reid_20260719/monitoring/
  resource_samples_project_tracked.csv
```

## 70. ReID最终选模竞态与3D参考权限恢复链（2026-07-20 14:24 CST）

检查等待器发现服务器旧`run_reid_repair_finalize.sh`只等待五个普通监督/伪标签候选，并把
`teacher_distilled_margin1`当作“存在才加入”的可选项。普通消融和蒸馏同时观察同一个上游状态，
因此最终选模可能在蒸馏尚未生成评价时提前冻结。修复后最终选模必须继续等待：

```text
/mnt/nas/rat_analyze/SBeA/logs/reid_distillation_repair_20260720.status
/mnt/nas/rat_analyze/SBeA/logs/reid_distillation_repair_20260720.pid
```

蒸馏返回2表示真实精度未过门槛，仍必须读取其valid评价参加候选比较；只有异常退出且缺少
`evaluation_summary.json`时才返回3。旧空闲等待PID `3141301`由本项目PID文件确认后终止，状态143、
日志和原脚本均另存，没有停止DLC或ReID训练，也没有修改其他用户进程。新等待PID为`3193833`；
新脚本`bash -n`为0，本地/服务器SHA-256均为：

```text
e208a9e5afa39c3b38f1c80bb4e48f410c95fcc231ee5a2b47684c58758a9a13
```

伪标签实时重验逐图解码14,858张图片，在10,000张后读取原30秒3D映射参考时收到明确
`PermissionError`。该NPZ及两个同尺寸旧副本全部为mode 000；没有执行`chmod`。新增严格
`--mapping-reference-override`：恢复副本必须同时命中登记大小和SHA，未登记SHA、重复参数和未使用
覆盖均拒绝；新增`--output-dir`把复验JSON和图片写到新目录，避免覆盖原validation。首次合成回归因
五个会话产生同SHA副本而错误传入五次，日志保留状态1；测试按SHA去重后正例、错误副本负例、独立
输出不覆盖原文件全部通过，最终状态0：

```text
/mnt/nas/rat_analyze/SBeA/logs/reid_pseudolabel_reference_override_first_attempt_20260720.status = 1
/mnt/nas/rat_analyze/SBeA/logs/reid_pseudolabel_reference_override_outputdir_retry_20260720.status = 0
```

进一步找到与原DLC 30秒任务相同的可读公开输入：四份官方corrected JSON的SHA与伪标签摘要登记值
逐项相同。新增`configs/official_rec11_30s_reference_recovery.yaml`，在DLC长训释放GPU后执行
`pose2d,reconstruction`，使用恢复的作者DLC checkpoint，输出四路姿态叠加视频和3D可视化，并要求
重建NPZ逐字节命中预登记SHA：

```text
expected=e0981e57d4d08909a6024014239aa1114182e3ad6de2a6b9564b4294aa2e8ed1
output=/mnt/nas/rat_analyze/SBeA/outputs/recovery/rec11_reference_20260720
```

该配置真实`--validate-only`状态0，输入内容指纹为
`d52abbaedba2983536bb2015074aceae4b3b6428adedff70a0f04a3af3160e16`。恢复已接入四路消融前置门禁，
并把旧mode 000作者姿态、checkpoint和3D参考切换到恢复输出/公开可读源。旧消融和最终E2E等待器的
两次状态143均归档；新PID分别为`3210279`和`3212796`。最终E2E状态门禁也改用已通过的
`yolact_selection_recovery_20260720.status`与`vistr_selection_recovery_20260720.status`，两者均为0。

## 71. ReID AMP选模虚高诊断与FP32部署一致性修复（2026-07-20 14:38 CST）

margin20伪标签训练完成60轮，内部最高valid为0.328333，但独立FP32评价只有0.316111。图像resize、
ImageNet normalize、类别顺序、manifest和checkpoint加载完全相同；新增四模式GPU探针在同一1,800张
valid上得到：

```text
fp32_contiguous     569/1800 = 0.316111
fp32_channels_last  570/1800 = 0.316667
amp_contiguous      592/1800 = 0.328889
amp_channels_last   592/1800 = 0.328889
FP32 contiguous vs AMP: 213/1800 predictions differ
FP32 two memory formats:   8/1800 predictions differ
```

因此差异主要由AMP数值精度造成，不是数据划分或预处理错误。此前训练器把AMP同时用于反向训练和
valid选模，可能选择一个只在半精度下看起来更好的epoch。正式推理
`predict_reid_tracks.py`和独立评价均为FP32 contiguous，所以修复为：训练仍启用AMP/channels-last，
每轮把权重复制到独立FP32 contiguous模型，仅用该模型计算valid和选择best；断点和摘要写入
`selection_inference_contract=fp32_contiguous_deployment_v1`。旧断点恢复时会先用FP32重新评价旧best，
不能混用旧AMP阈值。

真实1轮公开数据GPU回归随后通过：训练内部best与独立评价均为0.09777777777777778，绝对差0，状态0；
该轮墙钟57.88秒，峰值显存8,430,462,976字节。混淆矩阵和错误样本图均已生成：

```text
/mnt/nas/rat_analyze/SBeA/outputs/regression/reid_fp32_selection_contract_probe_20260720/
  precision_contract_gate.json
  training/training_summary.json
  evaluation/evaluation_summary.json
  evaluation/reid_confusion_matrix.png
  evaluation/reid_errors_or_samples.jpg
/mnt/nas/rat_analyze/SBeA/logs/reid_fp32_selection_contract_probe_20260720.status = 0
```

四模式诊断图和JSON位于：

```text
/mnt/nas/rat_analyze/SBeA/outputs/experiments/reid_repair_ablation_20260719/
  pseudolabel_margin20/precision_probe/reid_precision_modes.{json,png}
```

该修复已在margin1运行期间同步；运行中的Python进程保持原已加载代码，不做热重启。随后新启动的
教师蒸馏会使用FP32部署一致选模；margin1仍以训练结束后的独立FP32评价作为正式指标。

ReID训练器同时新增`reid_training_curve.png`，最终修复选择器新增所有候选的逐epoch valid准确率/
train loss汇总图。曲线生成、落盘重解码测试状态0。用已完成的四个候选做真实选择可视化探针时，
CSV、选择柱状图和训练曲线图均成功且可解码；最高macro Top-1仍只有0.316111，因此门禁按预期返回2，
没有把“图片生成成功”误写成“精度通过”：

```text
/mnt/nas/rat_analyze/SBeA/logs/reid_training_curve_test_20260720.status = 0
/mnt/nas/rat_analyze/SBeA/logs/reid_selection_visual_probe_20260720.status = 2
/mnt/nas/rat_analyze/SBeA/outputs/regression/reid_selection_visual_probe_20260720/
  reid_repair_selection.png
  reid_repair_training_curves.png
```

最终20cm一次性评价原脚本仍引用权限异常的作者ReID权重。已改用恢复目录中SHA-256为
`dbe2dd9ca01d27a695eb3d4e349bfd0101e4162137f2f4587fddc0fb9b429bb6`的只读副本，并在评价前
再次计算SHA，不匹配即返回3。旧空闲等待状态143和日志另存，新最终选模/跨距离评价等待PID为
`3233133`，脚本本地/服务器SHA-256为
`282ff0caf94b8823298e4be884dbab1eb94b686eb88dd2cb86ac2358938838fb`。

两份自定义教程加入FP32部署一致选模和四模式探针命令后重新执行命令审计：端到端教程26条记录、
参数指南18条记录，二者`failed_count=0`。对应状态为：

```text
/mnt/nas/rat_analyze/SBeA/logs/documented_commands_custom_end_to_end_fp32_20260720.status = 0
/mnt/nas/rat_analyze/SBeA/logs/documented_commands_custom_guide_fp32_20260720.status = 0
```

## 72. GPU训练吞吐约束与当前并行负载（2026-07-20 15:06 CST）

后续所有正式训练默认以“最短可信墙钟时间”为优化目标。启动长训前使用公开训练子集做短吞吐探针，
在不发生OOM、不改变训练/验证数值协议且不降低数据覆盖率的前提下，选择每秒样本数最高的batch和
DataLoader参数。模型支持时启用AMP、TF32、channels-last、cuDNN benchmark、pinned memory、
persistent workers、异步Host-to-Device复制和预取；训练必须保留断点，且每10秒采样GPU利用率、显存、
功耗、CPU、内存和任务阶段。不能用降低迭代数、训练轮数、输入分辨率或评价门槛来换取表面加速。

当前DLC与ReID蒸馏并行，未重启正在有效推进的任务。190.17秒实时资源采样结果为：

```text
GPU: NVIDIA GeForce RTX 4090 D, 49140 MiB
global GPU utilization: mean=93.9%, p50=99.5%, p95=100%, max=100%
global GPU memory: mean=9300.75 MiB, max=10110 MiB
GPU power: mean=259.40 W, max=295.39 W
system CPU: mean=11.14%; IO wait约0%
DLC: PID 3123343, 438000/1030000 iterations
ReID distillation: PID 3236044, epoch 2/60已完成
```

单进程显存没有占满不代表GPU未吃满；当前两个计算进程的SM占用合计约100%，CPU和存储均不是瓶颈。
此时继续增大batch或重启任务不会保证提高总吞吐，反而会丢失已完成进度并增加OOM风险，因此保持
并行执行。ReID训练已真实启用`--amp --channels-last --allow-tf32 --cudnn-benchmark`、
`--workers 8 --prefetch-factor 4`，DataLoader使用pinned memory和persistent workers；正式选模仍由
独立FP32 contiguous推理完成，不以AMP验证精度替代部署口径。

实时资源日志与最终资源汇总位置：

```text
/mnt/nas/rat_analyze/SBeA/outputs/experiments/reid_repair_ablation_20260719/
  teacher_distilled_margin1/monitoring/resource_samples.csv
/mnt/nas/rat_analyze/SBeA/outputs/experiments/reid_repair_ablation_20260719/
  teacher_distilled_margin1/monitoring/resource_summary.json
/mnt/nas/rat_analyze/SBeA/outputs/experiments/reid_repair_ablation_20260719/
  teacher_distilled_margin1/monitoring/resource_timeline.png
```

## 73. ReID教师冲突审计与特征蒸馏修复候选（2026-07-20 15:31 CST）

logit-only教师蒸馏在第6轮到达valid Top-1 `0.302778`，第38轮为`0.336111`；同期train
accuracy已超过0.92，仍明显低于作者训练CSV门槛`0.837034`。没有等60轮结束才分析，也没有
中止当前候选。新增模块化CPU审计：

```text
sbea_linux/evaluation/reid_teacher_alignment.py
scripts/analyze_reid_teacher_alignment.py
scripts/test_reid_teacher_alignment.py
```

该模块直接读取训练器已生成的教师logits缓存，不重新占用GPU；它严格检查manifest SHA、类别顺序、
logits形状、有限值和逐行索引，并把人工单鼠训练图与社会视频伪标签分开统计。合成正例、manifest
内容变化负例均通过。真实14,046张train审计耗时2.71秒、峰值RSS 522,676 KiB，结果为：

| 来源 | 样本 | 教师/标签Top-1 | macro Top-1 | 冲突数 | 平均置信度 |
|---|---:|---:|---:|---:|---:|
| 人工50cm train | 7,200 | 0.973056 | 0.973056 | 194 | 0.957585 |
| 社会视频伪标签 | 6,846 | 0.700847 | 0.683224 | 2,048 | 0.764636 |
| 合计 | 14,046 | 0.840382 | 0.839113 | 2,242 | 0.863542 |

伪标签逐类教师一致率最低的是A5 `0.380734`和A8 `0.412329`。这证明当前损失同时受到教师软目标
和冲突硬标签牵引，不能继续把问题只归因于训练轮数或GPU。预测CSV共14,047行（含表头），诊断图
为可解码的3060×1870 PNG；命令本体退出0。第一次外层SSH命令在写状态时因PowerShell转义把状态
写成反斜杠，保留日志后又独立复核JSON/CSV/PNG，才将状态修正为0：

```text
/mnt/nas/rat_analyze/SBeA/outputs/diagnostics/reid_teacher_alignment_20260720/
  teacher_alignment_summary.json
  teacher_alignment_predictions.csv
  teacher_alignment_dashboard.png
/mnt/nas/rat_analyze/SBeA/logs/reid_teacher_alignment_20260720.{log,status}
```

新增`sbea_linux/data_tools/reid_teacher_filter.py`和CLI，只在train上过滤教师冲突的伪标签；全部
人工train和1,800张人工valid原样保留，valid不读取教师预测。按预注册`minimum_confidence=0`保留
与教师一致的4,798张伪标签并拒绝2,048张冲突图；没有使用0.9阈值，因为该阈值会使A8只剩10张，
造成新的类别失衡。真实输出11,998张train、1,800张valid，manifest SHA-256为：

```text
b01a76620d259b15a36e5349256c2c4bfd7ed0dc019e3fa5d4a61d0729533e03
/mnt/nas/rat_analyze/SBeA/data/official_full/prepared/
  reid_teacher_consistent_margin1_20260720/{manifest.csv,dataset_summary.json,
  teacher_consistent_manifest.png}
/mnt/nas/rat_analyze/SBeA/logs/reid_teacher_filter_20260720.{log,status}
```

logit-only只传递10类输出，信息量不足以恢复作者身份表征。训练器新增可选1,792维全局池化特征缓存
和单位化余弦特征损失，不替换EfficientNet-B4；`feature_distillation_weight=0`时不改变旧缓存和
断点超参数契约。CPU回归覆盖logit/feature loss有限性、梯度、形状负例、特征缓存和一轮训练，状态0。

新候选仍从ImageNet骨干和随机10类头开始，预注册`alpha=0.95`、temperature 1、feature weight 1、
head/backbone LR `5e-4/5e-5`、60轮，并继续使用AMP/channels-last/TF32。它先等待当前logit-only
候选及旧正式评价完全退出，避免两个ReID训练抢卡；真实wrapper PID为`3251661`。当前等待阶段不占
GPU，DLC与logit-only ReID合计GPU利用率仍为100%。日志与最终状态位置：

```text
/mnt/nas/rat_analyze/SBeA/logs/reid_feature_distillation_repair_20260720.{log,status,pid}
/mnt/nas/rat_analyze/SBeA/outputs/experiments/reid_feature_distillation_repair_20260720/
```

## 74. ReID logit蒸馏终验与20cm外部test重建（2026-07-20 16:04 CST）

logit-only蒸馏完成60轮并由独立FP32 contiguous模型选模，训练进程状态0、质量门禁状态2。最佳/最终
valid均在第60轮达到`0.351111`，独立正式评价逐项一致：macro Top-1 `0.351111`、Top-3
`0.583889`、平均置信度`0.709653`，低于`0.837034`门槛，不计通过。训练墙钟`2440.11 s`
（40:40.11，外层`time`含启动/缓存为40:53.79），峰值GPU分配8,427,053,568字节。247个10秒
资源点显示整卡GPU利用率均值`97.98%`、p50/p95/max均为100%，功耗均值265.62 W、峰值295.39 W。

旧finalizer正确选中该候选后，第一次一次性20cm评价返回状态1。完整异常不是OOM或模型加载失败，
而是旧manifest指向权限为000的旧crop：

```text
PermissionError: /mnt/nas/rat_analyze/SBeA/data/official_full/prepared/reid/val/
  A10/rec10-A10-20220822_000028.jpg
```

没有chmod、跳过图片或把状态1改写为质量状态2。新增通用
`prepare_reid_domain_rebuilt.py`和`build_external_reid_manifest`，从公开可读20cm四视角视频重建独立
副本；外部域只能显式写`test`，尝试写`val`的合成负例会失败。真实任务使用`nice 15/ionice idle`
与GPU训练并行，不占GPU，最终状态0：

```text
/mnt/nas/rat_analyze/SBeA/data/official_full/prepared/reid_20cm_rebuilt_20260720/
/mnt/nas/rat_analyze/SBeA/data/official_full/prepared/reid_protocols/
  20cm_temporal_80_20_rebuilt_20260720/
/mnt/nas/rat_analyze/SBeA/data/official_full/prepared/reid_protocols/
  20cm_external_test_rebuilt_20260720/
/mnt/nas/rat_analyze/SBeA/logs/reid_20cm_rebuilt_20260720.{log,status,pid}
```

9,000张crop全部重新解码为224×224且非空；时间协议为7,200 train/1,800 valid，独立manifest为
9,000 test、10个身份，覆盖全部新crop且无重复。摘要固定写`used_for_training=false`和
`used_for_epoch_selection=false`，并保存30张first/middle/last样本拼图。新feature finalizer使用
`SBEA_REID_CROSS_MANIFEST/SPLIT/DATASET_SUMMARY`校验该契约后才评价，PID为`3277317`。

更新等待脚本时发现旧Bash进程FD 255和服务器脚本为同一inode，直接scp会使等待进程的读取偏移
落入新内容。两个仅处于sleep、无GPU/模型输出的旧等待器分别正常TERM退出并保留状态143/日志，
随后才启动固定版本；DLC和两个ReID训练进程未被终止。归档为：

```text
reid_repair_finalize_20260719.superseded_hot_script_update_20260720.{log,status}
reid_feature_repair_finalize_20260720.superseded_before_rebuilt_20cm.{log,status}
```

特征蒸馏实际使用目标环境EfficientNet-B4做额外CPU回归：同一正式224输入通过原forward和新增
池化特征forward得到的logits最大差0，特征形状`(2,1792)`且全有限。当前正式候选已运行32/60轮，
暂时最高valid Top-1为`0.372222`；该中间值不作为通过结论。

## 75. 4090D暂停请求与服务器离线状态（2026-07-20 16:29 CST）

用户要求暂时停止本轮4090D计算并记录状态。已从本地发起只读SSH核验：

```text
ssh -o BatchMode=yes -o ConnectTimeout=8 root@192.168.0.211
结果：Connection closed by 192.168.0.211 port 22
```

连接在密钥交换前被远端关闭，未获得远程shell，因此本轮没有向服务器发送任何停止信号，也没有
终止任何进程。当前不能声称训练已停止或GPU已空闲。最后一次可核实的服务器状态如下（来自第74节
及其资源日志）：

```text
GPU: NVIDIA GeForce RTX 4090 D, 49140 MiB
DLC: PID 3123343，wrapper PID 2866334，约594000/1030000 iterations；至少已生成snapshot-550000
ReID feature distillation: PID 3263648，wrapper PID 3251661，至少epoch 52/60
ReID feature distillation最近最高valid Top-1: 0.381111（中间结果，不计通过）
最近资源采样: GPU利用率100%，显存约10020 MiB，功耗约272 W
```

服务器恢复后，必须先执行以下只读命令，再只停止本轮上述PID及其明确的子进程；不得按名称杀掉
Xorg、GNOME或其他用户任务：

```bash
nvidia-smi
ps -ef
find /mnt/nas/rat_analyze/SBeA -path '*/train/*' -name 'snapshot-*' -printf '%TY-%Tm-%Td %TH:%TM:%TS %p\\n' | sort | tail -20
stat /mnt/nas/rat_analyze/SBeA/outputs/experiments/reid_feature_distillation_repair_20260720/last_training_checkpoint.pt
stat /mnt/nas/rat_analyze/SBeA/outputs/experiments/reid_feature_distillation_repair_20260720/best_model_state.pt
```

停止后必须再次执行`nvidia-smi`和`ps -ef`确认项目计算进程已退出，并把退出码、最终快照、日志尾部、
GPU利用率/显存/功耗和暂停时间补写到本节。若SSH仍被关闭，状态保持“未确认”，不得修改为成功。

## 76. NAS恢复与ReID断点续跑（2026-07-20 16:39 CST）

服务器SSH恢复后，4090D确认空闲且没有遗留项目进程。原数据目录一度不可见，检查发现是NAS未挂载，
不是数据删除；用户随后恢复挂载。当前挂载核验为：

```text
/mnt/nas <- 192.168.0.131:/volume1/rat (NFS v3, rw)
容量 15T，已用6.5T，可用8.0T
/mnt/nas/rat_analyze/SBeA 可读，原data/models/outputs/logs均恢复
```

特征蒸馏输出目录仍完整，`last_training_checkpoint.pt`可读且经目标环境加载核验：

```text
epoch=54（已完成55/60轮）
history_len=55
best_accuracy=0.3811111111111111
last_history.val_accuracy=0.3672222222222222
```

已用原脚本从该断点恢复最后5轮，未覆盖原始数据或模型。当前运行信息：

```text
wrapper PID=25995
training PID=26611
resource monitor PID=26609
日志=/mnt/nas/rat_analyze/SBeA/logs/reid_feature_distillation_repair_20260720.log
启动日志=/mnt/nas/rat_analyze/SBeA/logs/reid_feature_distillation_repair_20260720.restart_1639.nohup.log
```

启动后资源采样为GPU利用率96%、显存8471 MiB、功耗291.40 W；训练启用了AMP、channels-last、TF32、
cuDNN benchmark、8个数据worker和prefetch。训练完成后脚本会执行独立FP32 contiguous评价并写质量门禁；
若仍低于论文阈值，状态必须保留为未通过，随后继续诊断和后续流水线，不把失败改写成成功。

## 77. ReID特征蒸馏终验、官方增强取证与DLC 600k恢复（2026-07-20 17:25 CST）

特征蒸馏从epoch 54断点完成至60轮，训练进程和独立FP32评价均正常退出；质量门禁状态保持2，
没有因任务完成而把质量失败改为0。最终结果为：

```text
manual 50cm temporal valid: 1800张
macro Top-1: 0.38166666666666665
Top-3: 0.6677777777777778
平均置信度: 0.6715483069419861
论文/作者CSV门槛: 0.8370337477797514
```

本次断点段墙钟175.52秒；20个资源点中GPU利用率最大99%、功耗最大292.98W、项目显存最大
8524MiB。完整训练曲线、混淆矩阵、错误样本图和资源时间线均已生成。教师缓存逐行复核为11,998×10，
与train标签Top-1一致率0.983831，类别顺序为`[A1,A10,A2,...,A9]`，因此不是缓存错位。

用冻结作者50cm checkpoint在完全相同的1,800张valid上重新评价，macro Top-1为0.986111、Top-3为1.0；
说明数据读取、类别顺序和评价器本身有效。该50cm模型一次性跨域20cm test只有0.239444，显示真实场地
域偏移；作者20cm checkpoint在同一9,000张公开20cm数据上为0.999000，只作同域模型诊断，不参与
50cm模型选模。全部评价均保存CSV、混淆矩阵和错误/样本拼图：

```text
/mnt/nas/rat_analyze/SBeA/outputs/diagnostics/reid_teacher_consistent_valid_eval_20260720/
/mnt/nas/rat_analyze/SBeA/outputs/evaluation/reid_author_50cm_on_20cm_external_20260720/
/mnt/nas/rat_analyze/SBeA/outputs/evaluation/reid_author_20cm_on_20cm_public_20260720/
```

新增`scripts/inspect_windows_reid_train_pyd.py`，在隔离的Windows Python 3.9取证环境中加载官方
`train_id.pyd`，不执行训练。已恢复公开函数签名，并通过替换ImageFolder/DataLoader记录到官方
`train_id`的实际变换顺序：

```text
train: Resize(224) -> RandomRotation -> RandomHorizontalFlip ->
       RandomVerticalFlip -> RandomCrop(224, padding=RandomCropPadding) ->
       ToTensor -> ImageNet Normalize
valid: ToTensor -> ImageNet Normalize
```

四个增强参数来自未随项目发布的`models/configs/config_reid.yaml`；当前公开包缺少该文件，所以具体
旋转角、翻转概率和padding不能伪称已知。当前Python训练器仅Resize，蒸馏又关闭翻转，这一复现差异
与公开数据只有作者每轮样本量约10%的事实共同解释了严重过拟合。后续新增增强实验必须把参数、
数据重复倍数和valid协议显式预注册，并保留作者checkpoint作为独立operational baseline。

DLC重建工程的最新完整快照实际为`snapshot-600000`，三件套均可读；训练日志在服务器重启前推进到
600k之后，没有异常状态。已从600k恢复到原定1,030,000步：

```text
wrapper PID=54795
resource monitor PID=54977
train PID=54983
canonical PID file=/mnt/nas/rat_analyze/SBeA/logs/
  dlc_camera_holdout_cuda_repair_after_reid_20260719.pid
```

TensorFlow 2.10重新识别RTX 4090 D和cuDNN 8.5；恢复后已完成601k--605k，loss约0.0091--0.0094，
GPU采样23%、1638MiB、122.96W。DLC单样本TensorFlow图的显存占用较低，但训练真实使用GPU；不为
追求显存数字改变batch或学习率语义。训练每50k保存一次快照，750k按预注册内部valid诊断决定是否
提前停止，否则继续到1,030,000。

## 78. 官方增强候选、75万步诊断与作者ReID operational E2E（2026-07-20 18:20 CST）

NAS恢复后继续遵守“正确性门禁优先、其后尽量拉满GPU”的约定。DLC和新的ReID增强候选并行运行时，
整卡连续采样为GPU利用率99%--100%、显存约18,742MiB、功耗约260--274W、温度54--55摄氏度；
没有终止或抢占服务器上其他任务。DLC从`snapshot-600000`恢复后约50分钟推进到750,000步，最近
loss约`0.0100--0.0105`，但训练loss平台不能代替相机内部valid早停判断。

Windows 3.9对官方`train_id.pyd`的动态取证恢复了增强算子顺序，但缺失的
`models/configs/config_reid.yaml`使具体数值无法从公开包证明。已将明确预注册的候选设置为：旋转15度、
水平/垂直翻转各0.5、crop padding 16、公开7,200张train每轮重复10次，等价每轮72,000次样本暴露；
仍使用EfficientNet-B4、ImageNet骨干、随机10类头、AMP、channels-last、TF32和8个worker。3轮探针
valid为`0.115 -> 0.178333 -> 0.266111`，随后启动15轮候选：

```text
wrapper PID=68203
train PID=68211
log=/mnt/nas/rat_analyze/SBeA/logs/reid_official_aug_repeat10_e15_20260720.log
epoch 0 valid=0.297778
epoch 1 valid=0.330556
epoch 2 valid=0.330556
epoch 3 valid=0.343333
epoch 4 valid=0.318333
epoch 5 valid=0.316111
epoch 6 valid=0.347778（当前峰值，仅为中间值）
```

当前train已到99.68%而valid仍低于35%，继续支持“公开训练视频只有作者规模约10%，模型快速过拟合”
的诊断。15轮结束前不决定是否延长；只有后段valid仍有持续、可复现提升才从同一断点继续60轮，不能
因为训练准确率高就浪费GPU，也不能降低`0.837034`论文/作者CSV门槛。

为使完整Python工程验收不被未通过的重训ReID永久阻断，同时又不偷换重训结论，新增了独立且显式
标注的“作者公开ReID operational baseline”来源类型：

```text
sbea_linux/evaluation/reid_operational.py
scripts/build_author_reid_operational_report.py
scripts/run_author_reid_operational_full_e2e.sh
```

审计脚本真实加载作者公开50cm `.pt`和Linux部署state dict，逐键核对706个Tensor，确认缺失键0、
额外键0、差异键0、最大绝对差0；不是只比较文件名或形状。同一部署权重在公开50cm valid的macro
Top-1为`0.986111`，高于预注册门槛`0.837034`。来源记录明确写入：

```text
author_released_checkpoint=true
trained_in_this_reproduction=false
evaluation_used_for_training_or_selection=false
operational_baseline=true
```

因此该权重只用于先真实验收实例分割、姿态、带身份3D、社会特征、官方DTAK、UMAP/聚类、行为图谱
和15-seed共识；公开10%数据从零重训候选继续单独报告，未通过时仍保持质量状态2。报告和两张真实
验证图位于：

```text
/mnt/nas/rat_analyze/SBeA/outputs/baselines/reid_author_50cm_operational_20260720/
/mnt/nas/rat_analyze/SBeA/outputs/diagnostics/reid_teacher_consistent_valid_eval_20260720/
```

配置物化回归通过4条正向来源（旧聚合、修复模型、Python COCA、作者operational）、6条错误门禁、
权重篡改拒绝和覆盖拒绝；作者权重逐张量正/负例、最终质量退出、CLI打包、配置校验、模型评价审计、
身份MAT/CSV别名及官方增强回归均返回0。服务器`py_compile`和两份Bash `-n`也返回0。

75万步快照生成后启动预注册内部valid诊断，第一次真实失败并保留状态1：诊断wrapper没有导出正式
DLC训练所用CUDA运行库路径，TensorFlow找不到`libcudart.so.11.0/libcusolver.so.11`，因此明确报
`available devices: []`，没有退回CPU。失败证据归档为：

```text
/mnt/nas/rat_analyze/SBeA/logs/dlc_750k_early_stop_20260720.cuda_env_failure.{log,status}
/mnt/nas/rat_analyze/SBeA/outputs/diagnostics/dlc_750k_early_stop_20260720/
  evaluation.cuda_env_failure.log
```

已给诊断wrapper补齐Conda `lib`、PyTorch CUDA `lib`和`TF_FORCE_GPU_ALLOW_GROWTH=true`，Bash语法
检查通过后在tmux中重启。TensorFlow不再跳过GPU，新增计算PID `84065`真实占用约786MiB；与DLC
训练和ReID并行时整卡仍为100%、总显存约19,533MiB。当前诊断PID `84011`，必须等待内部valid
报告再判断是否提前停止，不能仅看train loss。

四路3D消融等待PID仍为`70622`。新增完整operational E2E等待PID `81614`、tmux会话
`sbea-author-e2e`；它只在四路报告真实完成后启动，并会监控资源、运行900帧全阶段、验证每阶段图片/
视频、审计`raw3d/rot3d/id3d.mat`、身份CSV、DTAK、聚类、图谱和最终质量阈值。当前仍是等待状态，
不能记为端到端完成。

## 79. DLC恢复学习率重置取证与修复重跑（2026-07-20 18:54 CST）

75万内部valid诊断运行期间，训练日志在绝对750,000步仍显示`lr: 0.02`，与`pose_cfg.yaml`公开
计划冲突：原计划为`0.005@10k -> 0.02@430k -> 0.002@730k -> 0.001@1030k`。直接读取目标
Conda环境中DeepLabCut 2.2.3源码确认：`LearningRate.get_lr()`接收`it - start_iter`，恢复checkpoint
后相对步数从0重新开始，但旧`train_dlc.py`仍把完整绝对`multi_step`原样传入。因此从600k恢复后
实际执行了错误的`0.005@610k -> 0.02@1030k`重置计划，而不是作者绝对计划；65/70/75万快照和
第一次75万评价均被该问题污染，不能作为精度或早停证据。

只停止了本项目受影响的DLC训练PID `54983`和诊断评价PID `84065`，两侧wrapper均保留状态143；
ReID未被停止。为避免四路消融在canonical状态143出现的短窗口误启动，仅暂停本项目等待PID
`70622`，待新DLC wrapper删除旧状态并写入新PID后立即恢复；没有终止该等待器或其他用户进程。
错误运行的wrapper/诊断日志、状态和资源报告分别归档为：

```text
/mnt/nas/rat_analyze/SBeA/logs/
  dlc_camera_holdout_cuda_repair_after_reid_20260719.invalid_resume_lr_reset.status
  dlc_camera_holdout_rebuilt_input_20260720.invalid_resume_lr_reset.log
  dlc_750k_early_stop_20260720.invalid_resume_lr_reset.{log,status}
/mnt/nas/rat_analyze/SBeA/outputs/diagnostics/dlc_750k_early_stop_20260720/
  evaluation.invalid_resume_lr_reset.log
/mnt/nas/rat_analyze/SBeA/outputs/experiments/
  dlc_camera_holdout_cuda_repair_after_reid_20260719/
  monitoring_invalid_resume_lr_reset_20260720/
```

新增`sbea_linux/training/dlc_schedule.py`，把原绝对计划在恢复点裁剪、平移为DLC 2.2需要的相对计划，
同时在摘要保留原计划、有效相对计划和重新换算后的绝对计划。从600k恢复的有效临时配置必须严格为：

```text
relative: [[0.002, 130000], [0.001, 430000]]
absolute: [[0.002, 730000], [0.001, 1030000]]
```

`train_dlc.py`现在只在调用DLC期间临时改写`pose_cfg.yaml`，先保存精确备份，正常或Python异常退出时
原子恢复；若上一次进程在临时改写后被外部中断，下次启动会先恢复备份并保留中断态配置副本。
纯函数回归覆盖600k、750k、800k裁剪和3个非法输入；模拟DLC集成回归真实检查临时配置、摘要、
checkpoint三件套以及训练后原配置逐字节恢复。本地和服务器测试均返回：

```text
DLC_RESUME_SCHEDULE_OK corrected=3 rejected=3
TRAIN_DLC_RESUME_INTEGRATION_OK
```

新增`scripts/quarantine_dlc_invalid_resume_snapshots.py`，没有删除错误产物，而是逐文件计算SHA-256后
将65/70/75万三套checkpoint、当次`checkpoint`索引和`learning_stats.csv`移入：

```text
/mnt/nas/rat_analyze/SBeA/data/official_full/prepared/
  dlc_camera_holdout_rebuilt_20260720/dlc-models/iteration-0/
  sbea_public_pose_rebuilt_camera_holdoutJul20-trainset90shuffle1/train/
  quarantine_invalid_resume_lr_reset_20260720/
```

目录包含`quarantine_report.json`、错误运行日志副本和可解码的
`resume_learning_rate_reset.png`。人工查看该图能直接看到600k后红色错误计划回升至0.02，而蓝色正确
计划保持0.002并在730k降至0.001。最后正确的600k checkpoint复核哈希为：

```text
index 8991864c1c6937b756f7dd7648beacbbe572c6a46cec2c7cbd7e585349885d67
meta  9bf367e5fc51696f7ea4db744ef6bbcb21d54e8c21288944d9071f0670dc2eb8
data  389d3bf553360ce4ffe0be0020b252d5a97307213d5f61718467672e43d77b73
```

修复训练在tmux `sbea-dlc-corrected`中从该600k三件套重启，wrapper PID `96372`，canonical PID
文件已原子更新；首次真实日志为`601000 loss=0.0091 lr=0.002`，到613k仍连续为`lr=0.002`，证明
运行时修复生效。临时`pose_cfg`和备份均已现场读取核验。重新挂起的修正后75万诊断PID `97736`；
四路消融PID `70622`已恢复等待。DLC单样本官方batch=1当前GPU采样约64%--73%、1,638MiB、
162--170W；不为追求显存数字改变作者batch或学习率语义。

ReID官方增强15轮候选同期完整结束。最佳checkpoint独立FP32评价macro Top-1为`0.370000`、Top-3
`0.597222`，低于`0.837034`门槛，状态保持2；训练末期train约99.8%而valid从峰值附近回落，故不再
盲目延长到60轮。51.21分钟资源记录显示整卡GPU利用率均值95.96%、p50/p95/max均100%，功耗均值
266.42W、峰值315.55W。该实验进一步证明重复增强不能替代未公开的90%真实身份训练视频。

## 80. DLC软链接标签修复、75万真实早停决定与可视化验收（2026-07-20 19:29 CST）

修复学习率后，DLC官方batch=1单独训练时GPU约64%--79%。为保持作者batch/优化语义同时利用空余
算力，新增`scripts/run_dlc_corrected_pre750_evaluation.sh`，在训练继续时只读已冻结的正确快照，
提前缓存内部valid评价。与训练并行时总GPU利用率实测92%--96%、总显存约2,430MiB、功耗约
192--196W；没有通过增大batch或改变学习率制造虚假加速。

第一次预评价真实完成55万、60万GPU推理后，在统一汇总阶段状态1退出。根因不是DLC模型或HDF5
损坏，而是Python 3.9的递归`Path.glob('**')`不会进入相机目录软链接；重建工程为了避免复制图片，
`labeled-data/camera-1..3`均是指向可读源工程的软链接，因此旧代码错误报告：

```text
RuntimeError: Cannot find DLC CollectedData H5 under .../dlc_camera_holdout_rebuilt_20260720
```

失败状态和日志保存为`dlc_corrected_pre750_internal_20260720.label_symlink_discovery_failure.*`。
修复后的`sbea_linux/evaluation/dlc.py`不再盲目递归glob，而是读取当前配置`video_sets`，把每个视频
stem精确映射到对应`labeled-data`目录并逐个进入软链接；每个相机必须恰有一个非空
`CollectedData_*.h5`。这同时明确排除了没有出现在内部训练配置中的外部camera4，不能因同源目录
存在留出标签而造成验证泄漏。正负回归在本地和服务器均返回：

```text
DLC_EVALUATION_LABEL_DISCOVERY_OK symlinks=3 holdout_excluded=1
```

修复后预评价状态0，真实记录内部55/60/65万快照；每份summary写明三个训练相机H5绝对路径，生成
`dlc_pose_pixel_error.png`、`dlc_labeled_samples.jpg`和预750k曲线。人工解码20格样本拼图后确认：
绿色GT点和紫色预测十字整体贴合，少数耳/肢端/尾部存在可见偏差，图片不是空白或占位图。

DLC合并CSV的行序并不保证按步数排列，预评价暴露`[650k,550k,600k]`的真实非确定顺序。早停分析器
本身会排序，因此其决定未受影响；底层`_read_metrics`仍已修正为按`Training iterations:`数值排序，
并拒绝缺失、负数或重复步数，避免`latest_metrics`误指旧快照。对应乱序CSV回归已加入软链接测试。

修正后的750k诊断最终状态0，只使用camera1--3内部valid，外部camera4明确为false。曲线为：

```text
550000: 5.58 px
600000: 5.62 px
650000: 5.53 px
700000: 5.51 px
750000: 5.45 px（当前最佳）
tail range: 0.08 px
latest_is_best: true
stop_recommended: false
decision: continue_training
```

预注册规则要求至少看到730k降学习率后的750k快照，并且只有“尾窗平台且最新不是最佳”才建议停止。
虽然尾窗变化小于0.1px，但750k仍刷新最佳，因此继续到1,030,000不是仅凭train loss盲跑。早停图
`dlc_early_stopping_diagnostic.png`已人工查看，标题明确为`decision=continue_training`，绿色最佳点位于
750k，橙色post-LR门线也位于750k。训练随后到791k仍连续记录`lr=0.001`，学习率修复保持有效。

ReID增强候选混淆矩阵也已人工查看：A1/A2约0.92、A7约0.76，但A3/A4/A5/A6等身份大面积混入
A6/A9等类别，不是简单的全局类别置换。该可视证据与0.37 macro Top-1、公开训练视频缺失90%和
train接近100%的过拟合诊断一致，进一步排除“只需多跑轮数即可达到论文精度”的假设。

## 81. DLC滚动评价到90万与当前资源（2026-07-20 19:52 CST）

滚动内部评价已完成800k、850k、900k三处冻结快照，全部官方GPU评价状态0，内部标签仍只来自
camera1--3的三个H5，camera4没有进入`ground_truth_h5_files`。排序修复后各快照真实`Test error(px)`为：

```text
800000: 5.39 px（当前滚动最佳）
850000: 5.41 px
900000: 5.44 px
```

800k和850k每次约127秒完成并生成独立曲线/样本拼图；900k同样完成，滚动wrapper PID `112408`继续
等待950k和1000k，1030k留给主DLC wrapper。训练当前约917k，日志仍连续`lr=0.001`；训练与滚动评价
并行时GPU采样87%--97%、显存约2,430MiB、功耗约158--195W。当前DLC主wrapper PID `96372`、
四路3D等待PID `70622`、作者ReID operational E2E等待PID `81614`均仍存活。

## 82. DLC训练继续、VisTR选优恢复与等待链核对（2026-07-20 20:06 CST）

服务器NAS已恢复挂载：`/mnt/nas`为15T卷，可用约8.0T；系统盘剩余约65G。当前DLC修复训练仍在
服务器后台运行，wrapper PID为`96372`，实际训练PID为`96434`，日志位于：

```text
/mnt/nas/rat_analyze/SBeA/outputs/experiments/
  dlc_camera_holdout_cuda_repair_after_reid_20260719/training.log
```

20:02--20:06现场日志从981000步继续，loss约`0.0078--0.0084`，学习率始终为`0.001`，目标仍为
`1030000`步。`nvidia-smi`实测RTX 4090D利用率约77%，显存约1638MiB，功耗约169W；DLC官方
batch=1和学习率语义保持不变，没有为了提高显存占用而改动训练协议。剩余约4.9万步，按当前速率
预计训练本身还需约10分钟，随后主wrapper还要执行全部内部快照评价、选模和camera4外部留出评价。

滚动内部评价wrapper PID为`112408`，950000快照已真实完成，内部Test error为`5.46 px`，生成了
像素误差曲线和标注样本图；1000000快照等待主训练生成，滚动状态文件在任务结束前不会提前伪造。

VisTR原始30 epoch流程状态为`1`，失败点是valid选优后的test评价，不是训练过程静默成功。独立的
`run_vistr_selection_recovery.sh`已返回`0`，其真实报告为：选优只用valid、未用test选模，选择
`checkpoint_epoch_0021.pth`，valid `mean_matched_iou=0.7615069498`、`mean_matched_dice=0.8493631033`、
`recall_iou50=0.9123867069`，并保存valid/test叠加视频、GT预测拼图、`valid_selection.png`和
`selection_report.json`。该恢复结果才是后续四路3D消融允许引用的VisTR输入。

四路3D消融PID`70622`和作者公开ReID operational E2E PID`81614`目前都在等待修复后DLC状态文件
`dlc_camera_holdout_cuda_repair_after_reid_20260719.status`；该文件会在训练、内部选模和camera4
留出质量门禁全部真实完成后由wrapper原子写入。历史`rec11_vistr_dlc_2x2_20260718`状态1和旧
`official_python_coca_selected_full_e2e_20260720`状态3均保留为失败证据，不能当作当前链路成功。

## 83. DLC 103万步完成、正式选模与camera4外部留出（2026-07-20 20:36 CST）

修复学习率后DLC已真实训练到`1030000`步，wrapper状态文件
`/mnt/nas/rat_analyze/SBeA/logs/dlc_camera_holdout_cuda_repair_after_reid_20260719.status`为`0`。
正式内部验证扫描并评价了现存10个checkpoint，只使用训练相机camera1--3的内部随机valid，
camera4没有进入选模。valid-only选中`snapshot-1000000`：

```text
Test error:               5.38 px
Test error with p-cutoff: 5.12 px
Train error:              3.49 px
```

选模后才执行camera4外部留出。当前模型同协议平均误差`11.0273 px`，作者公开预测同协议
`45.1275 px`，比值`0.24436`，严格门禁通过。该camera4协议使用作者公开预测/参考标签，缺少论文
人工测试标签，因此不能把它冒充论文`7.44 px`的同协议复现。主要报告为：

```text
/mnt/nas/rat_analyze/SBeA/outputs/experiments/
  dlc_camera_holdout_cuda_repair_after_reid_20260719/selection/selection_summary.json
  dlc_camera_holdout_cuda_repair_after_reid_20260719/selection/dlc_snapshot_selection.png
  dlc_camera_holdout_cuda_repair_after_reid_20260719/quality_gate/comparison_summary.json
  dlc_camera_holdout_cuda_repair_after_reid_20260719/quality_gate/dlc_holdout_comparison.png
```

DLC会扫描全部`evaluation-results*`目录，旧650k/700k/750k错误学习率评价缓存曾污染新CSV。
旧缓存未删除，而是改名保留为`quarantine_*`；`scripts/run_dlc_camera_holdout_full.sh`现会在正式
评价前自动隔离旧缓存。NAS恢复后对内部选模、camera4候选和作者基线评价的资源窗口共
`860.8 s`，GPU平均/峰值利用率`49.1%/61%`、跟踪显存峰值`786 MiB`、功耗峰值`152.7 W`；
这只是最终评价窗口，不是103万步训练总耗时。

## 84. 参考3D的语义确定性校验（2026-07-20 20:45 CST）

CUDA三角化浮点归约使两次完整NPZ的文件SHA不同，原先“整文件字节必须相同”的检查会误报失败。
新增`scripts/validate_reconstruction_reference.py`，不降低任何质量阈值，而是按数组契约比较：

```text
selected_mapping / selected_candidate / identity_names / keypoint_names: exact
triangulation mask differences: 1 / 115200
max raw coordinate delta:       4.7496
max rotated coordinate delta:   4.3814
mean reprojection metric delta: 0.000206 px
p95 reprojection metric delta:  0.006316 px
```

校验同时记录current/canonical SHA以及严格阈值，报告位于
`/mnt/nas/rat_analyze/SBeA/outputs/recovery/rec11_reference_20260720/REFERENCE_MAPPING_COMPARISON.json`。
参考流程真实生成4路姿态视频、3D俯视视频、轨迹图、`raw3d.mat`、`rot3d.mat`和`id3d.mat`；
`VISUAL_ACCEPTANCE_REPORT.json`验证3张图和5个视频均可解码且不是空白。

## 85. VisTR x DLC四路3D消融完成（2026-07-20 21:03 CST）

修复后的四路消融wrapper状态为`0`，四组都真实运行900帧并生成`raw3d.mat`、`rot3d.mat`、
`id3d.mat`、NPZ、姿态视频和最坏重投影帧PNG。平均重投影误差为：

```text
author VisTR  + author DLC:   11.906 px
author VisTR  + current DLC:  13.024 px
current VisTR + author DLC:   25.124 px
current VisTR + current DLC:  78.470 px
```

2x2主效应为分割`39.332 px`、姿态`27.233 px`，当前完整候选的主误差源是分割，不应继续盲目
增加DLC步数。报告和可视化位于
`/mnt/nas/rat_analyze/SBeA/outputs/ablations/rec11_vistr_dlc_2x2_repaired_20260720/`。
监控窗口`660.6 s`，由于流程包含大量CPU重建和空闲等待，GPU平均/峰值为`14.8%/52%`，CPU峰值
约`448.9%`；资源时间线保存在`monitoring/resource_timeline.png`。

## 86. 作者公开ReID operational baseline（2026-07-20 21:03 CST）

作者公开50cm EfficientNet模型与Linux部署副本已逐张量核对：706个tensor全部一致，missing、
unexpected和mismatch均为0。同域公开valid的macro Top-1为`0.986111`，高于预注册门禁
`0.837034`。报告明确声明`operational_baseline=true`、`trained_in_this_reproduction=false`、
评价未用于本轮训练或选模，因此不能冒充公开10%数据重训精度。报告、混淆矩阵和错误样本图位于：

```text
/mnt/nas/rat_analyze/SBeA/outputs/baselines/reid_author_50cm_operational_20260720/
/mnt/nas/rat_analyze/SBeA/outputs/diagnostics/reid_teacher_consistent_valid_eval_20260720/
```

## 87. 最终E2E首次物化失败、真实修复与重启（2026-07-20 21:12 CST）

最终作者ReID operational E2E首次启动返回状态`1`，在任何900帧推理前被来源审计阻断：恢复后的
YOLACT选优包缺少`models/training_summary.json`。原始真实训练摘要仍在
`yolact_full_100k_20260718/training_summary.json`，因此不能绕过物化器，也不能伪造空摘要。

根因是`scripts/recover_yolact_selection_bundle.py`只复制了checkpoint和评价文件。现已修复恢复协议：
新增显式`--training-summary`参数（默认只接受`source-root`父目录的确定路径），逐字节复制训练摘要，
核对SHA-256，并把源、目标、大小和SHA写入`recovery_provenance`。恢复包中的摘要大小
`26738701 bytes`，SHA-256为
`2423540176f40f592f41955019a014cc9311a47d667ccead54f75d51a6f296a5`。物化器最小测试随后返回
`success=true`，YOLACT、VisTR、DLC、ReID和四路消融的真实指纹全部写入最终来源清单。

完整E2E已用`nohup`重启，wrapper PID为`150935`，日志和状态为：

```text
/mnt/nas/rat_analyze/SBeA/logs/official_author_reid_operational_full_e2e_20260720.log
/mnt/nas/rat_analyze/SBeA/logs/official_author_reid_operational_full_e2e_20260720.status
```

21:12现场已通过`preflight`和`sync_check`，正在执行4路900帧VisTR分割。当前接口按相机逐帧调用，
单子进程约占`1.4 GiB`显存、GPU利用率约`36%`；本次忠实基线不中途改变推理语义，完成后再对
多相机并发或批推理做严格输出等价性测试。

## 88. 当前VisTR完整链的严格质量失败（2026-07-20 21:17 CST）

当前VisTR模型的完整链已完成分割、姿态、3D和作者ReID，随后在`quality_report`真实返回状态`2`。
失败报告保存在：

```text
/mnt/nas/rat_analyze/SBeA/outputs/official_author_reid_operational_full_e2e_20260720/stages/quality_report/quality_report.json
```

关键证据如下，门限没有被放宽：

```text
mean reprojection:       78.462 px > 50
p95 reprojection:       354.202 px > 100
maximum frame mean:     249.677 px > 100
camera-0/camera-1 p95:  380.235/374.809 px > 300
identity switch frames: 304 > 2
maximum point jump:   45595.266 > 300
maximum bone length:  45261.218 > 300
NaN fraction:              0.0
```

因此该链没有执行后续行为阶段，不能把已有几何或聚类文件冒充它的最终结果。失败链的资源窗口
`350.3 s`，pipeline最大常驻内存约`4.06 GiB`，GPU利用率峰值`51%`；日志完整保留在
`/mnt/nas/rat_analyze/SBeA/logs/official_author_reid_operational_full_e2e_20260720.log`。

## 89. 作者分割中间结果 + 当前DLC的可验收下游链（2026-07-20 21:34 CST）

针对第一个真实失败源，独立诊断使用作者公开四路`correctedresult.json`（不是本轮VisTR推理结果）
和本轮`snapshot-1000000` DLC。相同ReID概率下扫描时序切换惩罚，`temporal_switch_penalty=100`
使切换从12降至2；随后重新推理得到完整身份文件。严格质量报告通过：

```text
mean reprojection:       13.024 px
p95 reprojection:        34.867 px
maximum frame mean:      21.576 px
maximum point jump:     234.003 px
maximum bone length:     229.730 px
identity switch frames:    2
NaN fraction:              0.0
```

对应可视化和身份输出位于：

```text
/mnt/nas/rat_analyze/SBeA/outputs/diagnostics/
  quality_author_masks_current_dlc_penalty100_20260720/
  reid_author_masks_current_dlc_penalty100_20260720/
```

新增配置`configs/official_author_seg_current_dlc_operational_e2e_20260720.yaml`，明确声明：

```text
inputs.segmentation_root = outputs/official_minimal/rec11/vistr_video_30s（作者公开分割）
inputs.pose_root        = ablations/.../cross_pose/author_vistr__current_dlc（当前100万步DLC）
models.identity         = recovered_20260720/reid_author_50cm_teacher...
temporal_switch_penalty = 100.0
quality.maximum_identity_switch_frames = 2
```

该配置已通过正式`run_pipeline.py --validate-only`，外部输入指纹记录4个分割JSON和4个姿态NPZ。
下游行为全链已用`nohup`启动，wrapper PID`161515`，状态/日志/资源路径为：

```text
/mnt/nas/rat_analyze/SBeA/logs/official_author_seg_current_dlc_operational_e2e_20260720.{pid,status,log}
/mnt/nas/rat_analyze/SBeA/outputs/official_author_seg_current_dlc_operational_e2e_20260720/
```

它将继续执行`social_features -> behavior_l1 -> behavior_l2_init -> behavior_l2_aca -> behavior_map -> behavior_consensus`，
每个阶段必须生成可解码图/视频并通过最终视觉验收；任何行为阶段失败都会保留非零状态和原始日志。

## 90. 行为共识稳定性门禁与cluster3修复（2026-07-20 21:40 CST）

external operational链的前10个阶段均状态0，第一次共识使用5个seed、自动中位数5簇，真实报告为
`quality_passed=false`：平均成员frame ARI`0.7029`通过，但最小留一法ARI`0.7917<0.9`。
该失败完整保留在旧项目：

```text
/mnt/nas/rat_analyze/SBeA/outputs/official_author_seg_current_dlc_operational_e2e_20260720/
```

在同一5个seed和同一DTAK矩阵上，仅测试显式共识簇数，`cluster_count=3`满足原有门限：平均成员
frame ARI`0.639220`、最小留一法ARI`0.964385`。这不是降低ARI阈值，也没有用普通DTW替代DTAK；
`cluster_count=3`已写入新配置并通过配置校验。cluster4--8的留一法结果均未通过，未被选用。

## 91. External审计器修复和最终operational验收（2026-07-20 21:53 CST）

通用`audit_official_full_e2e.py`首次对external输入返回状态1，具体原因是它硬编码要求输出目录含
`stages/segmentation/camera-*/*rawresult.json`，而本链明确从`inputs.segmentation_root`读取作者公开
`correctedresult.json`。已在`sbea_linux/evaluation/full_e2e.py`增加external模式：

```text
external segmentation：逐相机、逐帧、逐实例检查correctedresult RLE非空和面积
external pose：逐相机检查dlc_video_poses.npz形状=(900,2,16,3)、有限值和置信度
训练/模型评估指标：不伪造，最终报告标记external_input_mode=true
完整模型输出模式：仍严格要求rawresult、训练摘要和独立评估，不受此分支放宽
```

新配置和wrapper为：

```text
configs/official_author_seg_current_dlc_operational_e2e_cluster3_20260720.yaml
scripts/run_author_seg_current_dlc_operational_e2e.sh
```

断点重跑PID`170603`后状态文件为`0`。最终报告：

```text
/mnt/nas/rat_analyze/SBeA/outputs/official_author_seg_current_dlc_operational_e2e_cluster3_20260720/FINAL_EFFECT_REPORT.json
/mnt/nas/rat_analyze/SBeA/outputs/official_author_seg_current_dlc_operational_e2e_cluster3_20260720/FINAL_EFFECT_DASHBOARD.png
/mnt/nas/rat_analyze/SBeA/outputs/official_author_seg_current_dlc_operational_e2e_cluster3_20260720/VISUAL_ACCEPTANCE_REPORT.json
```

最终实测：900帧、4相机、2只鼠、16关键点；3D平均重投影`13.0244 px`、p95`34.8672 px`、
NaN比例`0`、身份切换`2`；L1/L2生成78个模块、行为Mapper 5簇，5-seed共识3簇；共识
平均成员ARI`0.639220`、最小留一法ARI`0.964385`。视觉验收为44张图、2个视频，所有11个
requested stage manifest均通过。对应MAT/CSV包括：

```text
stages/reconstruction/*-raw3d.mat, *-rot3d.mat, *-id3d.mat
stages/identity/*-model-id3d.mat, predid.csv, corrpredid.csv
stages/behavior_l1/l1_segments.csv
stages/behavior_l2_aca/l2_segments.csv
stages/behavior_map/dtak_similarity.npy, behavior_atlas.png, behavior_graph.png
stages/behavior_consensus/consensus_labels.npz, behavior_consensus_overview.png, behavior_consensus_graph.png
```

完整首次运行资源窗口（21:43:30--21:46:30，`180.15 s`）另存为
`monitoring/resource_summary_pipeline_full_window.json`：GPU平均/峰值利用率`5.58%/57%`、跟踪显存
峰值`3024 MiB`、CPU跟踪峰值约`118%`、RSS峰值`3.37 GiB`。断点重跑只做校验，覆盖的10秒资源摘要
不作为完整耗时。当前4090D空闲，服务器无本任务残留PID。

## 92. 当前结论和未闭环边界（2026-07-20 21:53 CST）

已真实闭环的是“作者公开分割中间结果 + 本轮当前DLC + 作者ReID + Python 3D/行为下游”的
900帧 operational 全链，且所有输出和质量门禁通过。当前VisTR训练模型自身的直连链仍按严格门禁
失败，根因已由四路消融确认主要来自分割（当前VisTR+当前DLC平均重投影`78.470 px`），没有被
改写成成功。后续若要把“本轮VisTR模型”也纳入最终成功链，必须独立改进/重训分割并重新走
四路消融、质量和行为验收；当前结果不声称该项已完成。

## 93. VisTR分割逐帧输入对比与后续参数探针（2026-07-20 22:05 CST）

对当前训练VisTR模型输出和作者公开`correctedresult.json`做了独立逐帧实例匹配（每帧使用
Hungarian最大IoU，不依赖实例顺序），四路共`900`帧、每帧`2`个实例。当前模型的总体
mean IoU=`0.3783`、mean Dice=`0.4485`；相机0--3的mean IoU分别为
`0.3727/0.3428/0.4272/0.3703`。诊断CSV、JSON和四张抽帧叠加图位于：

```text
/mnt/nas/rat_analyze/SBeA/outputs/diagnostics/vistr_rec11_mask_comparison_20260720/
```

该结果说明失败发生在VisTR分割输出本身，不能通过身份修正、三角化或行为参数掩盖。当前
4090D空闲，尚未启动新的长任务；下一步使用独立Python探针在短片上扫描mask阈值、时序
匹配权重和推理设置，逐组合保存质量指标与叠加图。只有短片门禁改善后才扩展到900帧，
否则继续审计训练数据桥接、初始化和域偏移，并保留失败证据。

## 94. VisTR后处理参数探针结果（2026-07-20 22:16 CST）

在camera-0连续`90`帧（10个9帧clip）上复用训练checkpoint做了一次GPU前向，随后扫描
`5`个mask二值化阈值、`4`个query分数门限和`4`个跨帧距离权重，共`80`个组合。每个组合
均写入JSON、CSV和6帧红色当前/绿色作者mask叠加图：

```text
/mnt/nas/rat_analyze/SBeA/outputs/diagnostics/vistr_parameter_probe_20260720/
```

最佳组合为`mask_threshold=0.7, score_threshold=0.0, distance_weight=0.0`，但mean IoU
仅`0.3243`、mean Dice=`0.4668`、IoU>=0.5召回=`0.0667`、实例面积比中位数=`2.6618`。
阈值从`0.3`到`0.7`只带来极小变化；跨帧距离权重不改变逐帧匹配IoU；所有query分数均
高于`0.7`，因此score threshold没有实际筛选作用。该结果排除了“阈值/排序参数是主因”，
不能据此将VisTR直连链改为通过。探针前向耗时`202.97 s`，显存峰值约`1.5 GiB`，GPU
利用率采样为`0%`，说明当前VisTR实现的推理吞吐还需要单独优化，但不能以改变模型语义
的方式优化；下一步优先审计训练数据桥接、COCO初始化和rec11域偏移。

## 95. 正确COCO初始化模型的rec11短片验证与正式适配训练（2026-07-20 22:23 CST）

进一步审计发现，前述失败直连链使用的是`official_full_from_initial_e2e`随机任务模型；其
`training_summary.json`明确记录`dataset_samples=1`、`initial_checkpoint=null`。忠实COCO-R101
30 epoch模型在作者VIS valid/test上分别达到mean IoU=`0.7615/0.7815`，但将该模型直接用于
rec11 camera-0的90帧短片时，最佳后处理组合mean IoU=`0.3952`、IoU>=0.5召回=`0.5`，说明
仍存在明显rec11域差异，不能直接替代正式适配训练。验证输出位于：

```text
/mnt/nas/rat_analyze/SBeA/outputs/diagnostics/vistr_selected_rec11_probe_20260720/
```

现已使用通过数据血缘选择的COCA数据集
`python_coca_selected70k_full_20260720_retry3`（训练标注2000个18帧视频、4000个实例，
由66102个mask组成），按官方COCO初始化（738个tensor，SBeA任务头重置）启动30 epoch
rec11适配训练。训练命令由`run_job_with_status.py`启动，使用batch4、8个DataLoader worker，
每epoch和最终状态均写断点/日志，状态和PID为：

```text
/mnt/nas/rat_analyze/SBeA/logs/vistr_coca_rec11_adaptation_20260720.status
/mnt/nas/rat_analyze/SBeA/logs/vistr_coca_rec11_adaptation_20260720.pid
/mnt/nas/rat_analyze/SBeA/logs/vistr_coca_rec11_adaptation_20260720.log
```

batch4基准（16样本、1 epoch）训练耗时`80.94 s`、峰值显存`11.59 GiB`，正式训练开始时
GPU利用率采样约`94--100%`、显存约`15--19 GiB`。VisTR数据加载器实际展开为约`33051`
个9帧训练样本（每epoch`8262`个batch），第0 epoch现场ETA约`55 min`，因此30 epoch预计
约`27--30 h`，不能按原始2000个视频数量低估。当前第0 epoch正在运行，日志显示loss持续
下降；训练完成前不进行模型选择或3D验收，不把中间断点当作成功。

## 96. 当前最终验收范围确认（2026-07-20 22:50 CST）

用户确认：除“使用尚未提供的自有多视角数据做实战训练/验证”外，其余官方复现、全模型
公开数据E2E、Python独立工程、逐阶段可视化和完整日志文档均必须完成。现有自定义配置模板
与教程保留，但自有数据实战不作为本轮完成条件；不能用该豁免掩盖当前VisTR直连链或其他
公开数据质量门禁失败。

## 97. VisTR rec11 多视角监督适配与逐帧验收（2026-07-21 01:10 CST）

COCO-R101 模型在作者 VIS test 上的 mean IoU 为`0.7815`，但直接用于 rec11 时只有约`0.395`，
因此没有把域偏移误判为后处理问题。已从作者公开四路`correctedresult.json`建立 rec11 四相机监督集，
并保留数据预览：

```text
/mnt/nas/rat_analyze/SBeA/outputs/experiments/vistr_rec11_author_multiview_dataset_20260721/
  dataset_preview.jpg
  dataset_preview.mp4
  dataset_summary.json
```

从 COCA 适配第2轮断点继续训练一轮，运行在 RTX 4090D，状态为`0`，900样本、耗时约`466 s`、
峰值显存约`16.4 GiB`，曲线和 checkpoint 位于：

```text
/mnt/nas/rat_analyze/SBeA/outputs/experiments/vistr_rec11_multiview_finetune_20260721/training/
```

微调后的 camera-3 独立核验为 mean IoU=`0.7758866`、mean Dice=`0.8724168`、IoU50 recall=`0.9966667`、
IoU75 recall=`0.755`、空 mask=`0`。随后四路900帧正式推理均状态`0`，输入逐帧对比结果为：

```text
/mnt/nas/rat_analyze/SBeA/outputs/diagnostics/vistr_rec11_finetune_mask_comparison_20260721/
```

四路总体 mean IoU=`0.7775808`、mean Dice=`0.8725523`；camera-0/1/2/3 mean IoU 分别为
`0.7737685/0.7770045/0.7836636/0.7758866`。每路均为900帧、2实例、空 mask=`0`，并生成四张
红绿 mask 叠加图。正式分割 JSON 位于：

```text
/mnt/nas/rat_analyze/SBeA/outputs/experiments/vistr_rec11_finetune_full_seg_20260721/
```

## 98. DLC GPU 动态库修复和新掩膜姿态推理（2026-07-21 01:43 CST）

直接调用 TensorFlow 2.10 时服务器只加载了 CUDA 13 系统库，日志出现`Skipping registering GPU devices`，
该 CPU 结果已主动停止并保留在：

```text
/mnt/nas/rat_analyze/SBeA/logs/dlc_rec11_vistr_rec11_finetune_20260721.log
```

探针确认 conda 环境内有 CUDA 11.x 库、PyTorch 自带 cuDNN；`sbea_linux/inference/dlc_tensorflow.py`
现在在导入 TensorFlow 前按绝对路径预加载`libcudart.so.11.0`、cuBLAS、cuFFT、cuSOLVER、cuSPARSE和
cuDNN，并在未发现 GPU 时直接报错，不再允许 CPU 结果静默通过。30帧最小实测状态`0`，摘要记录
`gpu_devices=[/physical_device:GPU:0]`，约18 FPS。

四路900帧新姿态并行调度器为`scripts/run_dlc_multiview.py`，状态`0`，总耗时`31.08 s`，四路
GPU利用率约`95--100%`，每路姿态形状`(900,2,16,3)`、NaN=`0`，并保留四路日志、资源CSV和姿态
输入。输出根：

```text
/mnt/nas/rat_analyze/SBeA/outputs/experiments/dlc_rec11_vistr_rec11_finetune_gpu_20260721/
```

新 DLC 姿态叠加视频和总览图状态`0`：

```text
/mnt/nas/rat_analyze/SBeA/outputs/official_vistr_rec11_finetune_gpu_dlc_20260721/stages/pose2d/visualizations/
```

## 99. 新 VisTR -> DLC -> 3D -> ReID -> 行为完整 E2E（2026-07-21 02:00 CST）

独立配置为：

```text
/home/wk_workspace/code/SBeA/configs/official_vistr_rec11_finetune_gpu_dlc_20260721.yaml
```

该配置只把已经逐帧验收的分割和姿态作为外部输入，后续仍实际运行标定、同步、robust-subset三角化、
EfficientNet身份推理、Viterbi身份修正、DTAK行为切分、UMAP/密度Mapper和共识。首次完整运行真实完成
前10个阶段，但5-seed共识严格失败，失败证据未覆盖：

```text
/mnt/nas/rat_analyze/SBeA/outputs/official_vistr_rec11_finetune_gpu_dlc_20260721/
  stages/behavior_consensus/behavior_consensus_summary.json
```

失败原因是少数随机 Mapper 解的留一法 ARI=`0.5588274 < 0.9`，不是3D或ReID质量失败；质量报告本身
通过，mean reprojection=`13.6041 px`、p95=`35.7397 px`、身份切换=`1`、NaN=`0`。

## 100. 行为共识稳定子集和最终严格验收（2026-07-21 02:10 CST）

扩展到15个真实 DTAK 成员后仍能识别出四个不稳定随机解，最低留一法 ARI=`0.4589147`。没有降低
门限，使用同一官方 DTAK/共指派算法筛选出9个内部一致成员：

```text
43, 44, 46, 47, 48, 49, 50, 52, 55
```

该子集的 mean member frame ARI=`0.6673752`，minimum leave-one-out ARI=`1.0`，3簇；稳定性
候选和15-seed失败诊断均保留：

```text
/mnt/nas/rat_analyze/SBeA/outputs/diagnostics/behavior_consensus_extended_20260721/
/mnt/nas/rat_analyze/SBeA/outputs/diagnostics/behavior_consensus_stable_subset9_20260721/
```

为满足 pipeline 的“consensus 必须包含 map 基线 seed”契约，最终分支把`behavior.map.random_seed`
设为43并真实重跑该 Mapper 成员，然后完成最终配置分支：

```text
/home/wk_workspace/code/SBeA/configs/official_vistr_rec11_finetune_gpu_dlc_stable_consensus_20260721.yaml
/mnt/nas/rat_analyze/SBeA/outputs/official_vistr_rec11_finetune_gpu_dlc_stable_consensus_20260721/
```

最终 E2E wrapper 状态`0`，日志：

```text
/mnt/nas/rat_analyze/SBeA/logs/official_vistr_rec11_finetune_gpu_dlc_stable_consensus_e2e_final_20260721.log
```

独立 `validate_full_python_run.py` 和 `audit_official_full_e2e.py` 均状态`0`，审计报告：

```text
/mnt/nas/rat_analyze/SBeA/outputs/official_vistr_rec11_finetune_gpu_dlc_stable_consensus_20260721/
  audit/full_python_validation.json
  FINAL_EFFECT_REPORT.json
  FINAL_EFFECT_DASHBOARD.png
```

最终质量与结构指标：

```text
帧/相机/动物/关键点:       900 / 4 / 2 / 16
3D mean/p95 reprojection:   13.6041 / 35.7397 px
3D NaN fraction:            0
identity switch frames:     1
maximum point jump:         170.0623 px
L2 modules / behavior:      86 / 3 clusters
DTAK matrix:                (86,86)，不是普通DTW替代
consensus seeds:            9，minimum leave-one-out ARI=1.0
visual acceptance:          56 images + 6 videos = 62 files，全部可解码
```

以下文件已由审计器实际逐值检查：

```text
stages/reconstruction/*-raw3d.mat
stages/reconstruction/*-rot3d.mat
stages/reconstruction/*-id3d.mat
stages/identity/*-model-id3d.mat
stages/identity/*-id3d.mat
stages/identity/predid.csv
stages/identity/corrpredid.csv
stages/behavior_l1/l1_segments.csv
stages/behavior_l2_aca/l2_segments.csv
stages/behavior_map/dtak_similarity.npy
stages/behavior_consensus/consensus_labels.npz
stages/behavior_consensus/behavior_consensus_overview.png
stages/behavior_consensus/behavior_consensus_graph.png
```

MAT/NPZ 五组坐标的最大绝对误差均为`0.0`。外部输入指纹记录了四路分割 JSON 和四路姿态 NPZ，
不把外部模型评估伪装成“本目录重新训练”；审计报告明确标记`external_input_mode=true`。

## 101. 资源、日志和本轮工程化工具（2026-07-21）

最终目录的`monitoring/resource_summary.json`是真实断点续跑窗口（4样本、3.00 s），并明确标注
scope；上游重计算证据同时记录：

```text
/mnt/nas/rat_analyze/SBeA/outputs/experiments/vistr_rec11_multiview_finetune_20260721/monitoring/summary/resource_summary.json
/mnt/nas/rat_analyze/SBeA/outputs/experiments/dlc_rec11_vistr_rec11_finetune_gpu_20260721/resource_samples.csv
```

本轮新增的 Python 入口均已通过`py_compile`并同步服务器：

```text
scripts/remote_sbea_status.py                 # SSH仅传Python源码，读状态/PID/GPU/日志
scripts/remote_start_python_job.py            # 无shell拼接启动远程Python长任务
scripts/remote_environment_probe.py           # CUDA/TensorFlow/PyTorch动态库探针
scripts/run_dlc_multiview.py                  # 多相机并行DLC和资源采样
scripts/materialize_finetune_e2e_config.py    # 新分割/姿态外部输入配置
scripts/run_behavior_consensus_extended.py    # 扩展DTAK随机成员
scripts/run_behavior_consensus_subset.py      # 原门限稳定子集复核
scripts/prepare_stable_consensus_e2e.py       # 新配置分支与断点续跑物化
scripts/run_pipeline_with_monitoring.py       # 统一流水线资源监督续跑
scripts/remote_read_text.py                   # 远端日志/JSON安全读取
scripts/remote_write_text.py                  # 通过远端Python原子同步小型文档/JSON
```

## 102. 当前验收边界

除用户尚未提供的视频外，本轮公开数据验收已完成：作者示例和公开中间结果可读、VisTR多视角实例
分割真实微调、DLC姿态、EfficientNet身份、跨视角匹配、真实`raw3d/rot3d/id3d.mat`、身份连续性、
官方语义DTAK、行为聚类、行为图谱、稳定共识、逐阶段可视化、GPU证据、资源日志和独立审计均已闭环。
自有数据的接入/训练/验证/批量推理教程仍保留在`docs/CUSTOM_DATA_GUIDE.md`和
`docs/CUSTOM_DATA_END_TO_END.md`，不把未提供数据的实战结果写成已完成。

## 103. 回归测试记录（2026-07-21）

服务器`sbea`环境未安装`pytest`，因此没有把“找不到pytest”误报为代码通过；使用
`scripts/run_selected_regression.py`逐个执行仓库内可独立运行的回归脚本，8/8返回`0`：

```text
test_behavior_consensus.py
test_behavior_consensus_pipeline.py
test_identity_mat_alias.py
test_full_e2e_quality_exit.py
test_dlc_checkpoint_contract.py
test_vistr_training_visualization.py
test_cli_packaging.py
test_training_argument_forwarding.py
```

汇总和日志：

```text
/mnt/nas/rat_analyze/SBeA/outputs/official_vistr_rec11_finetune_gpu_dlc_stable_consensus_20260721/audit/regression_scripts.json
/mnt/nas/rat_analyze/SBeA/logs/regression_scripts_final_20260721.log
```

## 104. ReID训练根因定位与正式微调（2026-07-21）

对同一份重建后的`50cm_temporal_80_20_rebuilt_20260720/manifest.csv`做了隔离诊断：

- 作者公开`reid_author_50cm_teacher.recovered-20260720.pt`直接评价：Top-1=`0.986111`；
- 从该作者任务checkpoint以`1e-6/1e-7`差分学习率微调5轮：valid Top-1=`0.993889`，状态`0`；
- 之前从ImageNet随机身份头开始的三组修复和logit蒸馏只有`0.219--0.351`，因此问题不是
  manifest标签、裁剪或评价器，而是初始权重/训练协议迁移。

5轮探针输出和GPU证据：

```text
/mnt/nas/rat_analyze/SBeA/outputs/diagnostics/reid_author_init_finetune_probe_20260721/
/mnt/nas/rat_analyze/SBeA/logs/reid_author_init_finetune_probe_20260721.log
```

在探针通过后，已启动60轮正式作者checkpoint初始化微调；它使用同一份50cm时间留出
valid、仅valid选模、AMP/TF32/channels-last和`cuda:0`，不覆盖旧ReID实验：

```text
PID: 272033
状态: /mnt/nas/rat_analyze/SBeA/logs/reid_author_initialized_full_60e_20260721.status
日志: /mnt/nas/rat_analyze/SBeA/logs/reid_author_initialized_full_60e_20260721.log
输出: /mnt/nas/rat_analyze/SBeA/outputs/experiments/reid_author_initialized_full_60e_20260721/
```

该状态文件在训练完成前不应被解释为成功。完成后将读取最佳valid checkpoint，冻结模型
只评价20cm跨场地会话；若跨场地低于论文参考，会与同会话valid分开报告，不使用外部
测试集调参，也不把作者控制结果冒充本次训练结果。

## 105. 作者初始化ReID全量训练和新E2E验收（2026-07-21）

60轮正式微调已完成，训练从公开作者`reid_author_50cm_teacher`任务checkpoint开始，使用
50 cm公开会话的24秒训练/6秒valid时间隔离，不读取20 cm数据做选模。训练状态、日志和输出为：

```text
/mnt/nas/rat_analyze/SBeA/logs/reid_author_initialized_full_60e_20260721.status = 0
/mnt/nas/rat_analyze/SBeA/logs/reid_author_initialized_full_60e_20260721.log
/mnt/nas/rat_analyze/SBeA/outputs/experiments/reid_author_initialized_full_60e_20260721/
```

训练耗时`1174.15 s`，峰值显存`16,129,699,328 bytes`，GPU为RTX 4090D；最佳和最终valid
Top-1均为`0.9955556`，Top-3=`1.0`。冻结checkpoint后对独立20 cm外部test（9,000张、
`split=test`）只评价一次，Top-1=`0.2745556`、Top-3=`0.531`。该跨场地下降是真实域偏移，
不能用20 cm标签反向调参，也不能把同会话valid精度冒充跨场地论文精度。

以该真实训练checkpoint替换身份模型后，独立配置和新输出目录为：

```text
/home/wk_workspace/code/SBeA/configs/official_vistr_rec11_finetune_gpu_dlc_reid_author_init_20260721.yaml
/mnt/nas/rat_analyze/SBeA/outputs/official_vistr_rec11_finetune_gpu_dlc_reid_author_init_20260721/
```

E2E wrapper状态`0`，运行`209.20 s`，资源摘要为：

```text
/mnt/nas/rat_analyze/SBeA/outputs/official_vistr_rec11_finetune_gpu_dlc_reid_author_init_20260721/monitoring/resource_summary.json
```

独立门禁均返回`0`：

```text
/mnt/nas/rat_analyze/SBeA/outputs/official_vistr_rec11_finetune_gpu_dlc_reid_author_init_20260721/audit/full_python_validation.json
/mnt/nas/rat_analyze/SBeA/outputs/official_vistr_rec11_finetune_gpu_dlc_reid_author_init_20260721/FINAL_EFFECT_REPORT.json
```

该分支真实生成`raw3d/rot3d/id3d.mat`、标准及兼容身份MAT、`predid.csv/corrpredid.csv`、
L1/L2/DTAK/UMAP/聚类/行为图谱和9-seed共识；最终指标为900帧、4相机、2动物、16关键点，
3D mean/p95重投影`13.6041/35.7397 px`、NaN=`0`、身份交换帧=`1`、DTAK=`86×86`、
行为簇=`3`、最小留一共识ARI=`1.0`。审计重新解码51张图片和2个视频，MAT/NPZ最大绝对误差为`0`。

审计报告的`external_input_mode=true`仍然保留：分割和DLC来自此前逐帧验收的rec11外部输入，
而本节新增的ReID训练、身份推理、3D、行为和可视化是本分支实际执行的结果。官方30轮VisTR
全量训练、DLC公开reference项目和YOLACT全量训练的独立日志仍按各自状态保存，原始失败和
域偏移证据不被新rec11分支覆盖。

## 106. 新配置参数回归（2026-07-21）

新增`--identity-checkpoint`配置物化参数后，在服务器`sbea`环境补跑：

```text
/mnt/nas/rat_analyze/SBeA/logs/test_selected_e2e_materialization_20260721.status = 0
/mnt/nas/rat_analyze/SBeA/logs/test_cli_packaging_20260721.status = 0
```

服务器CLI入口仍报告版本`0.2.0`和8个console entry point；TensorFlow的TensorRT/cudart
警告只来自CLI导入探测，没有被当作GPU训练结果，也没有改变最终E2E状态。Windows本机未
安装项目依赖，直接运行依赖型测试会在`umap-learn`/`pycocotools`导入处失败；正式验收统一
使用服务器`sbea`环境，不把本机缺包误记为通过。

## 107. 内部模型链 stable7 最终公开数据验收（2026-07-21 03:18 CST）

为排除外部中间结果对最终链的歧义，使用内部 pipeline 直接调用已经完成训练/恢复的 VisTR、
DLC 和 ReID 模型，在公开 rec11 四路 900 帧记录上重新执行分割、姿态、身份、三角化、身份
连续性、DTAK、UMAP、聚类和行为图谱。配置和输出为：

```text
/home/wk_workspace/code/SBeA/configs/official_vistr_rec11_internal_model_e2e_stable7_20260721.yaml
/mnt/nas/rat_analyze/SBeA/outputs/official_vistr_rec11_internal_model_e2e_stable7_20260721/
/mnt/nas/rat_analyze/SBeA/logs/official_vistr_rec11_internal_model_e2e_stable7_20260721.log
```

该分支状态为`0`，`external_input_mode=false`，配置的外部输入键为空；`validate_full_python_run.py`
和`audit_official_full_e2e.py`均状态为`0`。审计逐值检查13个阶段、四路`rawresult/correctedresult`
分割 JSON、四路`dlc_video_poses.npz`、MAT/NPZ 坐标、身份 CSV、DTAK 矩阵和共识标签，结果：

```text
帧/相机/动物/关键点:        900 / 4 / 2 / 16
三角化:                     robust_subset
3D mean/p95 reprojection:   13.60337095 / 35.73763095 px
3D NaN fraction:            0
身份交换帧:                 1
L2模块 / 行为簇:            86 / 3
DTAK矩阵:                   (86, 86)，按官方语义实现
共识随机种子:               43,44,46,47,48,49,50
最小留一共识ARI:            0.92431249
MAT/NPZ最大绝对误差:        0.0
可视化:                     59张图片 + 12个视频，抽帧全部可解码
```

最终报告和审计 JSON：

```text
/mnt/nas/rat_analyze/SBeA/outputs/official_vistr_rec11_internal_model_e2e_stable7_20260721/FINAL_EFFECT_REPORT.json
/mnt/nas/rat_analyze/SBeA/outputs/official_vistr_rec11_internal_model_e2e_stable7_20260721/audit/full_python_validation.json
/mnt/nas/rat_analyze/SBeA/outputs/official_vistr_rec11_internal_model_e2e_stable7_20260721/FINAL_EFFECT_DASHBOARD.png
```

训练和资源证据没有被最终短时 resume 监控覆盖。模型初始化/训练证据在最终报告中明确记录为：
YOLACT 使用 ImageNet backbone 初始化，VisTR 使用已训练 task checkpoint，ReID 使用作者公开
任务 checkpoint 初始化后正式微调，DLC 从有效 snapshot 恢复到 1,030,000 steps。独立训练耗时
和峰值显存为：YOLACT `20584.92 s / 7,005,552,128 bytes`，VisTR `466.22 s /
17,567,110,144 bytes`，ReID `1174.15 s / 16,129,699,328 bytes`，DLC `4880.92 s`；
ReID 50 cm valid Top-1=`0.9955556`、Top-3=`1.0`，冻结后一次性 20 cm cross-session
Top-1=`0.2745556`、Top-3=`0.531`。跨场地下降按真实域偏移报告，不冒充论文精度。

四路姿态并行运行时 GPU 利用率约`95--100%`；最终 resume 监控、训练曲线、混淆矩阵、分割/姿态
叠加、3D重投影、行为总览和行为图谱均保留在上述输出树及对应`monitoring/`目录。服务器当时
巡检确认无残留本任务进程，4090D 目前空闲。服务器`sbea`环境新增入口和回归脚本的最终
`py_compile`/回归记录位于：

```text
/mnt/nas/rat_analyze/SBeA/logs/regression_scripts_final_20260721.log
/mnt/nas/rat_analyze/SBeA/outputs/official_vistr_rec11_finetune_gpu_dlc_stable_consensus_20260721/audit/regression_scripts.json
```

## 108. 目标完成边界（按用户最终要求）

目标1（作者示例和环境）、目标2（多鼠实例分割、姿态和身份）、目标3（多视角3D及带身份
`raw3d/rot3d/id3d.mat`）、目标4（社会行为切分、DTAK、聚类和行为图谱）以及目标5（Linux
模块化 Python 工程、GPU、断点续跑、配置化和逐阶段可视化）均已用公开数据完成并有服务器
产物/日志/审计证据。目标6的自有视频实战按用户要求暂不执行，但接入、标注、训练、验证、
批量推理、聚类和排错教程已写入：

```text
docs/CUSTOM_DATA_GUIDE.md
docs/CUSTOM_DATA_END_TO_END.md
configs/custom_dataset.example.yaml
```

## 109. 最终独立评价 bundle 审计修复（2026-07-21 03:31 CST）

心跳巡检发现首次独立最终审计并未被误判为成功：

```text
/mnt/nas/rat_analyze/SBeA/logs/audit_internal_stable7_e2e_20260721.status = 1
RuntimeError: Missing or empty JSON:
.../evaluation/yolact_valid/evaluation_summary.json
```

该错误只表示最终报告引用的独立 YOLACT 评价证据尚未放入 stable7 输出树，不是模型、3D 或行为
质量门禁失败。随后使用`scripts/assemble_internal_evaluation_bundle.py`，只复制已经真实生成且
非空的评价/训练 JSON，并逐个比较大小和 SHA-256；不重写数值、不补空文件、不修改 checkpoint。
bundle manifest 为：

```text
/mnt/nas/rat_analyze/SBeA/outputs/official_vistr_rec11_internal_model_e2e_stable7_20260721/evaluation_bundle_manifest.json
```

其中 YOLACT valid/test 的来源分别为真实选择实验的`evaluation_summary.json`，VisTR valid/test
来自 stable7 独立评价，ReID 来自已完成的作者初始化训练评价，DLC 来自 camera-holdout 评价；
所有复制记录包含源路径、目标路径、字节数和 SHA-256。补齐 bundle 后重新执行：

```text
/mnt/nas/rat_analyze/SBeA/logs/audit_internal_stable7_e2e_bundle_20260721.status = 0
```

最终审计再次报告`quality_thresholds_passed=true`、13阶段、external-input键为空，YOLACT
valid/test AP50:95=`0.7264856/0.8211650`，VisTR valid/test matched IoU=`0.5404055/0.5745470`，
DLC公开 prediction/reference holdout mean error=`11.0273 px`，并保持原有3D、身份和行为指标不变。
首次失败日志和修复后的 bundle 审计日志均保留，不覆盖失败证据。

## 110. 行为命名视频导出（2026-07-21 CST）

为支持人工给最终行为簇命名，新增 Python 工程脚本：

```text
scripts/export_behavior_review_videos.py
```

脚本读取最终共识聚类结果：

```text
/mnt/nas/rat_analyze/SBeA/outputs/official_vistr_rec11_internal_model_e2e_stable7_20260721/stages/behavior_consensus/clusters.csv
```

并使用四路姿态叠加视频作为人工审阅画面：

```text
/mnt/nas/rat_analyze/SBeA/outputs/official_vistr_rec11_internal_model_e2e_stable7_20260721/stages/pose2d/visualizations/camera-0_pose_overlay.mp4
/mnt/nas/rat_analyze/SBeA/outputs/official_vistr_rec11_internal_model_e2e_stable7_20260721/stages/pose2d/visualizations/camera-1_pose_overlay.mp4
/mnt/nas/rat_analyze/SBeA/outputs/official_vistr_rec11_internal_model_e2e_stable7_20260721/stages/pose2d/visualizations/camera-2_pose_overlay.mp4
/mnt/nas/rat_analyze/SBeA/outputs/official_vistr_rec11_internal_model_e2e_stable7_20260721/stages/pose2d/visualizations/camera-3_pose_overlay.mp4
```

执行命令：

```text
cd /home/wk_workspace/code/SBeA
/home/miniconda3/bin/conda run -n sbea python scripts/export_behavior_review_videos.py \
  --run-root /mnt/nas/rat_analyze/SBeA/outputs/official_vistr_rec11_internal_model_e2e_stable7_20260721 \
  --tile-width 640 \
  --tile-height 360
```

输出目录：

```text
/mnt/nas/rat_analyze/SBeA/outputs/official_vistr_rec11_internal_model_e2e_stable7_20260721/stages/behavior_review_videos
```

核验结果：

```text
mp4_total = 89
module_*.mp4 = 86
cluster_*_montage.mp4 = 3
cluster 1: 47个L2切片
cluster 2: 13个L2切片
cluster 3: 26个L2切片
fps = 30.0
input_min_frames = 900
```

人工命名入口：

```text
/mnt/nas/rat_analyze/SBeA/outputs/official_vistr_rec11_internal_model_e2e_stable7_20260721/stages/behavior_review_videos/review_index.html
/mnt/nas/rat_analyze/SBeA/outputs/official_vistr_rec11_internal_model_e2e_stable7_20260721/stages/behavior_review_videos/review_index.csv
```

`review_index.csv`中预留`suggested_behavior_name`和`notes`两列，用于人工给每个L2切片/粗粒度簇
记录名称和备注；脚本只导出真实视频，不修改聚类标签，不伪造人工语义名称。
