# SBeA 官方复现与 Linux Python 迁移记录

最后更新：2026-07-17（Asia/Shanghai）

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
| Mapper 官方流程 | 已完成（Python迁移） | 完整 23,868,000 个 DTAK 值已重算并通过官方矩阵；11,934 模块 UMAP/聚类/图谱已重算；服务器无 MATLAB 的原样执行限制单列阻塞 |
| 独立 Linux Python 工程 | 已完成（公开数据验收） | 分层包覆盖训练、鲁棒3D、身份和全部行为阶段；GPU、断点、多格式输出及12阶段32个图片/视频已实测；自有数据实跑按用户要求暂缓 |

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

- 环境检查：`/mnt/nas/rat_analyze/SBeA/logs/environment_check_*.log`
- 下载日志：`/mnt/nas/rat_analyze/SBeA/logs/download_*.log`
- 长任务：tmux 会话名、日志、PID/命令和输出目录均追加记录到本文档。
- 每个输出都检查文件非空、结构、帧数、动物数、关键点数、NaN 比例；3D 结果额外检查身份连续性与重投影误差。

## 已知阻塞（不等于停止）

1. 官方 Tracker 的部分编排、COCA 和 3D 函数缺少 Python 源码，仅提供 Windows `.pyd`；已分别记录契约并迁移，不宣称二进制逐语句等价。
2. 服务器无 MATLAB，官方 Mapper 不能原样执行；公开 `.m` 算法已用官方中间结果逐项对照迁移。
3. 当前没有用户自有多视角视频与标定；按用户当前要求，自有数据实跑不属于本轮验收，已提供从采集、标注、四类训练、独立验证、批量推理到行为聚类/语义复核的完整教程。
4. rec11 的12帧作者/模型差异已定位为作者 CSV 的两段短翻转，模型概率和3D连续性均支持不翻转；但缺少外部可见身份真值，因此 temporal Viterbi 参数仍需在用户的人工身份验证片段上确定，不能用 rec11 作者CSV自证精度。
