# 公开全量数据：从任务初始化训练到行为图谱

本文记录 2026-07-18 启动的真实长任务。它与使用作者最终 checkpoint 的官方基线
分开存放，目的不是把短训练冒充论文收敛结果，而是验证 Linux/Python 工程能够使用
公开全量数据从训练初值一直运行到聚类和行为图谱。

## 1. 数据和不可回避的公开限制

Figshare 文件为 `SBeA_upload_data.zip`，大小 `17,499,141,394` bytes，MD5 为
`3b753b4a00accf596b349bbc9d4b3a44`。远端 ZIP 中有 36,647 个成员、34,552 个文件，
解压后约 21.40 GB；34,552 个文件全部使用 ZIP method 9（Deflate64）。标准 Python
`zipfile` 不能直接解这种压缩，因此工程使用
`sbea_linux.data_tools.extract_zip` 流式解码，并逐文件检查原始大小和 CRC。

公开数据包含：

- 33,718 张 SBM-VIS/VisTR JPG 和官方 train/valid/test 时序实例标注；
- 4 视角 pose reference 视频，以及两条鼠轨迹各 4 份 DLC CSV；
- 10 只动物在 50 cm 与 20 cm 场地的单鼠四视角身份视频和分割；
- rec11–rec15 双鼠四视角视频、标定、作者中间结果和 `id3d.mat`；
- 行为 MAT、中间聚类结果、行为示例视频和作者最终模型权重。

作者没有公开原始 DLC 人工标注工程、`pose_cfg.yaml` 和通用预训练文件。公开
`SM_fig1_data/gt_data/single_*.csv` 是 DLC 三层表头的 reference/prediction CSV：
实测每条 1,800 帧、16 关键点，置信度并非恒为 1。工程允许用它重建训练项目，但
摘要必须标记为“published reference CSV”，不能称为原始人工真值。VisTR 随机任务
初始化时只读取作者 checkpoint 的 `args` 还原结构，代码明确不访问其中的 `model`
权重；YOLACT 只使用官方 ImageNet ResNet-50 骨干；ReID 全参数随机初始化；DLC 使用
DeepLabCut 自带 ImageNet ResNet-50 初值。

## 2. 实际目录、PID和日志

```text
压缩包：/mnt/nas/rat_analyze/SBeA/data/official_full/archive/SBeA_upload_data.zip
解压目录：/mnt/nas/rat_analyze/SBeA/data/official_full/extracted
准备目录：/mnt/nas/rat_analyze/SBeA/data/official_full/prepared
实验输出：/mnt/nas/rat_analyze/SBeA/outputs/official_full_from_initial_e2e_20260718

下载 PID（Windows控制端）：26220
解压守护 PID：1751822（状态0，482.15秒，34,552文件）
数据准备首轮 PID：1767145（状态1，错误完整保留）
数据准备 retry1 PID：1790325
训练和E2E retry1 PID：1790326
独立评估与总审计 retry1 PID：1790327
训练和E2E retry2 PID：1884313
独立评估 retry2 PID：1884314
最终严格审计 retry2 PID：1884315
资源监控 retry2 PID：1884312
资源失败收尾 watchdog PID：1887758

下载日志：/mnt/nas/rat_analyze/SBeA/logs/download_official_full_20260718.log
解压日志：/mnt/nas/rat_analyze/SBeA/logs/extract_official_full_20260718.log
准备日志：/mnt/nas/rat_analyze/SBeA/logs/prepare_official_full_20260718.log
整链日志：/mnt/nas/rat_analyze/SBeA/logs/official_full_train_and_e2e_20260718.log
准备retry1日志：/mnt/nas/rat_analyze/SBeA/logs/prepare_official_full_20260718_retry1.log
整链retry1日志：/mnt/nas/rat_analyze/SBeA/logs/official_full_train_and_e2e_20260718_retry1.log
评估retry1日志：/mnt/nas/rat_analyze/SBeA/logs/official_full_evaluate_20260718_retry1.log
整链retry2日志：/mnt/nas/rat_analyze/SBeA/logs/official_full_train_and_e2e_20260718_retry2.log
评估retry2日志：/mnt/nas/rat_analyze/SBeA/logs/official_full_evaluate_20260718_retry2.log
最终retry2日志：/mnt/nas/rat_analyze/SBeA/logs/official_full_finalize_20260718_retry2.log
资源CSV：/mnt/nas/rat_analyze/SBeA/outputs/official_full_from_initial_e2e_20260718/monitoring/resource_samples.csv
```

三个服务器守护严格串联：下载文件只有在大小和 MD5 都通过后才由 `.part` 原子改名；
解压状态为 0 后才准备数据；数据准备状态为 0 后才启动 GPU 训练。任何阶段非零都会
停止后续阶段并保留错误、临时文件、日志和状态，不生成空结果。

查看状态：

```bash
cat /mnt/nas/rat_analyze/SBeA/logs/download_official_full_20260718.status
cat /mnt/nas/rat_analyze/SBeA/logs/extract_official_full_20260718.status
cat /mnt/nas/rat_analyze/SBeA/logs/prepare_official_full_20260718.status
cat /mnt/nas/rat_analyze/SBeA/logs/official_full_train_and_e2e_20260718.status
cat /mnt/nas/rat_analyze/SBeA/logs/prepare_official_full_20260718_retry1.status
cat /mnt/nas/rat_analyze/SBeA/logs/official_full_train_and_e2e_20260718_retry1.status
cat /mnt/nas/rat_analyze/SBeA/logs/official_full_evaluate_20260718_retry1.status
tail -f /mnt/nas/rat_analyze/SBeA/logs/official_full_train_and_e2e_20260718_retry1.log
nvidia-smi
```

## 3. 数据准备

准备入口是：

```bash
bash /home/wk_workspace/code/SBeA/scripts/run_official_full_prepare.sh
```

它执行以下可恢复步骤：

1. 把 YTVIS track RLE 展开为逐帧 COCO instance JSON；图像使用符号链接零拷贝，
   保留官方 train/valid/test，不把相邻帧重新随机拆分；输出掩码叠加拼图。
2. 50 cm 单鼠会话的 10 个身份全部作为 train，20 cm 不同会话全部作为 val；每帧
   合成与官方 ReID 输入一致的四视角 224×224 crop，并输出跨 split/身份拼图。
3. 用 4 视角×2 鼠×1,800 帧的 reference CSV 生成 14,400 个 DLC crop；低于配置
   置信度的点写为缺失值并计数，不静默补点；输出关键点叠加拼图和标准 DLC 工程。

首次全量准备在 camera-2 第800帧后按设计非零停止。逐CSV扫描确认14,400个鼠帧中有
36帧在阈值0.5下不足两个可靠关键点：35帧为0个、1帧为1个。修复不补造标签，也不
删除这些帧：仅用该帧 likelihood 最高的两个有限坐标定位 crop，原低置信关键点继续
写为NaN，并在 `fallback_crop_count`、`zero_confident_label_image_count` 和
`fallback_crop_policy` 中审计。retry1复用已校验的18,000张ReID crop和已写DLC crop，
首轮失败日志与状态1没有覆盖。

相关 Python 模块位于 `sbea_linux/data_tools/`，`scripts/` 下仅保留薄命令入口。

## 4. 训练和端到端运行

统一配置：`configs/official_full_from_initial_e2e.yaml`。后台入口：

```bash
nohup bash /home/wk_workspace/code/SBeA/scripts/run_official_full_train_and_e2e.sh \
  > /mnt/nas/rat_analyze/SBeA/logs/official_full_train_and_e2e_20260718.log \
  2>&1 < /dev/null &
```

也可在准备完成后直接调试：

```bash
cd /home/wk_workspace/code/SBeA
/home/miniconda3/bin/conda run --no-capture-output -n sbea \
  python scripts/run_pipeline.py \
  --config configs/official_full_from_initial_e2e.yaml \
  --device cuda:0
```

入口只对同一配置中明确位于消费者之前的 `vistr_train`、`reid_train`、`dlc_train`
三个生产者及其精确目标 checkpoint 路径识别为未来产物。其他视频、标定、数据集、
初始权重或任意路径仍必须实际存在。`--skip-input-existence-check` 继续只允许与
`--validate-only` 联用，正式运行会按安全负例返回2；整链结束后还会再次完整校验。

本轮工程验收预算为 YOLACT 10,000 iterations、VisTR 全33k帧2 epochs、ReID 20
epochs、DLC 50,000 iterations。所有训练都使用公开数据，但这不是作者的完全收敛
预算。论文给出的 YOLACT 上限为150k iterations，发布YOLACT文件为100k；发布VisTR
checkpoint是epoch 14且其中保存的计划总量为30 epochs；发布DLC snapshot为1.03M。
后续不能仅增加训练量：必须先修正数据协议、验证Linux批处理数值等价，并用独立valid
指标选择checkpoint，禁止使用test调参。

## 5. 最终必须检查

数值产物至少包括：

```text
*-rawresult.json
*-correctedresult.json
*-predid.csv
*-corrpredid.csv
*-raw3d.mat
*-rot3d.mat
*-id3d.mat
社会特征、L1/L2切分、DTAK/ACA结果、UMAP/聚类和行为图谱
```

可视化至少包括训练曲线/样本拼图、四相机分割视频、四相机2D姿态视频、3D骨架视频、
重投影/质量面板、身份时间线、社会特征、L1/L2切分、聚类嵌入和行为图谱。最终使用
`validate_visual_outputs.py` 实际解码，不只检查文件名。

效果报告必须分别给出：训练/验证损失，分割验证指标，DLC像素误差，ReID跨会话准确率
和混淆矩阵，3D NaN比例/重投影误差/身份交换，以及行为段数、簇数和图边数。质量阈值
在本次初始化实验中只记录失败而不阻止后续聚类，目的是看完整结果；这不等于把失败
指标判为合格。

## 6. 独立验证和最终效果审计

训练流水线之后由 `scripts/run_official_full_evaluate.sh` 串行运行，避免与训练争用同一
张GPU：

- YOLACT 在官方 valid/test 上计算 COCO mask AP50:95、AP50、AP75、AR 和匈牙利
  匹配 IoU，输出真值/预测拼图；
- VisTR 覆盖官方 valid/test 的所有视频和帧，计算匹配 IoU、Dice、IoU50/75 精度与
  召回，输出逐帧CSV、拼图和MP4；不足9帧的尾clip显式重复最后帧，填充输出不计指标；
- ReID 使用50cm训练会话对独立20cm会话验证，输出top1/top3、逐类准确率、混淆矩阵
  和错误样本拼图；
- DLC 调用官方 `deeplabcut.evaluate_network` 评价全部公开crop，输出train/test像素
  误差；为节省NAS空间只从完整预测H5抽样20张可视化，不为14,400张图逐张写PNG。

最终 `scripts/audit_official_full_e2e.py` 会重新读取RLE、2D NPZ、3D MAT/NPZ、身份CSV、
DTAK矩阵、聚类表、所有阶段status和可视化manifest，生成：

```text
FINAL_EFFECT_REPORT.json
FINAL_EFFECT_REPORT.md
FINAL_EFFECT_DASHBOARD.png
```

其中 `success` 只表示结构、形状、非空、有限数和独立评估全部完成；
`quality_thresholds_passed` 独立记录效果阈值，二者不会混为一谈。

## 7. 已发生的全量训练故障与断点续跑

retry1 中 YOLACT 成功完成 10,000 iterations：2,105.29秒，峰值 CUDA 分配
7,004,537,856 bytes；首/末总损失90.2363/5.77176，前/后100次均值
21.0340/6.34557。VisTR 随后在发布版掩码头的 batch=1 固定 reshape 处真实失败，
状态2和完整 traceback均保留。

Linux工程没有改写官方文件，而是在 `sbea_linux/training/vistr_batch.py` 对单个模型
实例安装批处理兼容前向。batch=8真实样本的最小前向和反向状态0，单步3.46秒，峰值
CUDA分配约21.0 GiB。retry2 从YOLACT成功状态继续，不重复训练；正式入口不使用skip。
资源监控每15秒写CSV，最终审计前由finalizer通知采样器正常收尾，再生成
`monitoring/resource_summary.json` 与 `monitoring/resource_timeline.png`。

## 8. retry2最终状态与论文精度差距（2026-07-18）

retry2实际运行到3D重建后严格失败，状态如下：

```text
official_full_train_and_e2e_20260718_retry2.status = 2
official_full_evaluate_20260718_retry2.status      = 2
official_full_finalize_20260718_retry2.status      = 2
official_full_resource_20260718_retry2.status      = 0
official_full_resource_watchdog_20260718_retry2.status = 0
```

资源状态0仅代表采样和失败收尾正常。当前from-initial目录中完成了四类训练、预检、同步、
四视角VisTR和四视角DLC；没有通过验收的`raw3d/rot3d/id3d`、身份CSV或行为聚类产物。
重建完整处理900帧后因平均重投影误差`126.391 px`超过`100 px`硬门限退出，没有降低
门限继续伪造下游成功。

对当前VisTR输出和作者发布的rec11 corrected masks进行900帧×4相机×2实例的逐帧
Hungarian匹配，得到7,200个实例IoU：均值`0.30423585`、中位`0.278791`、P05
`0.161576`，其中6,912个低于0.5。当前四相机预测mask平均面积分别为作者结果的约
`1.96/2.67/2.10/2.84`倍。分类分数约`0.9999993`且没有空mask，证明旧的“非空+
高置信度”结构门禁不足以判断几何质量；VisTR是本轮126 px重投影误差的首要上游原因。

四类训练的实际摘要为：

- YOLACT：10,000 iterations，2,105.29秒，峰值CUDA分配约7.00 GB，总损失
  `90.2363 -> 5.77176`；尚未完成独立valid/test评价，而且本轮训练结果没有回流生成
  COCA/VisTR数据，所以当前不是完整的YOLACT→COCA→VisTR训练闭环。
- VisTR：33,051个训练采样位置、2 epochs、6,284.36秒、峰值CUDA分配约37.16 GB；
  bbox/GIoU没有形成可信收敛，rec11作者mask对照IoU仅0.3042。Linux batch=8只通过
  最小前后向，还必须补batch=1官方等价及batch=N逐样本等价测试。
- ReID：20 epochs、826.88秒；训练准确率0.9497，跨场地最佳验证准确率0.1299、最终
  0.1124，接近10类随机水平且明显过拟合。当前50cm训练/20cm验证是跨场地协议，
  不等于论文“同一身份视频前4分钟训练、最后1分钟验证”；公开AVI每只仅900帧/30秒，
  不能把跨场地结果直接换算成论文精度。
- DLC：默认ImageNet ResNet-50训练50,000 iterations、570.55秒，loss约
  `0.11625 -> 0.02017`。当前14,400 crop来自论文规模的公开reference/validation CSV，
  原始人工训练工程未发布；内部80/20划分不能作为无泄漏的论文精度证明。

作者Source Data的可比目标已独立提取：姿态14,400个全数据样本的16关键点平均误差
均值约`7.441 px`，4,602个近距离样本约`9.659 px`；十鼠单图宏平均准确率约
`83.26%`，多鼠图像身份和3D身份平均精度分别约`92.35%/92.89%`；PAIR-R24M上层
14类行为聚类纯度为`0.77±0.16`。论文“超过90%身份精度”不能错误解释成每只鼠单图
分类都超过90%。

后续按以下顺序执行，不直接启动下一轮长训练：

1. 解耦模型独立评价与E2E状态，让YOLACT/VisTR/ReID/DLC即使下游失败也能分别产生
   完整指标、混淆矩阵和可视化。
2. 验证VisTR Linux batch前向、损失和梯度等价；增加valid IoU/Dice、mask面积和
   置信度校准门禁。
3. 对同一900帧运行作者VisTR/当前VisTR×作者DLC/当前DLC四组受控消融，量化分割与
   姿态各自对重投影误差的贡献。
4. 重建YOLACT循环自训练→人工/规则复核→COCA→VisTR数据闭环，再按valid指标恢复到
   长预算；test只用于最终一次验收。
5. ReID同时保留论文时间划分和跨场地泛化两套报告；公开视频不足部分明确记录为数据
   阻塞，不通过训练/测试泄漏补造论文成绩。
6. 将姿态公开reference集恢复为独立评价集，另建训练来源；无法获得作者人工训练集时，
   报告“公开数据回归”而不是“严格论文训练复现”。
7. 3D达到作者checkpoint的同记录Python基线后再进入身份、行为切分、ACA/DTAK、UMAP、
   聚类和图谱；PAIR-R24M另做监督cluster-purity验收。

预计完成修正后的长预算需要约38–45 GPU小时。retry2资源采样时长8,137.29秒，整卡
GPU利用率平均88.27%、P50/P95均100%，全卡显存最高42,765 MiB；2026-07-18本次审计
结束时GPU无计算进程。

## 9. 独立模型评价最终结果与YOLACT首个根因（2026-07-18）

第8节目标1已经实际完成。评价入口已与3D/E2E状态解耦，只依赖四类训练成功状态和各自
checkpoint；六项评价均返回0并通过图片/视频实际解码及路径安全审计。总墙钟约3分，
其中DLC完整14,400 crop评价约1分58秒。独立资源监控覆盖190.18秒：GPU利用率均值/
最大32.3%/57%，项目显存最大46,946 MiB、功耗最大256.04 W、温度最大50 C。

```text
主PID：2027291
/mnt/nas/rat_analyze/SBeA/logs/official_full_evaluate_current_models_20260718.log
/mnt/nas/rat_analyze/SBeA/logs/official_full_evaluate_current_models_20260718.status = 0
/mnt/nas/rat_analyze/SBeA/outputs/official_full_from_initial_e2e_20260718/evaluation/MODEL_EVALUATION_REPORT.json
/mnt/nas/rat_analyze/SBeA/outputs/official_full_from_initial_e2e_20260718/evaluation/MODEL_EVALUATION_DASHBOARD.png
/mnt/nas/rat_analyze/SBeA/outputs/official_full_from_initial_e2e_20260718/monitoring/model_evaluation_current_models_20260718/
```

| 模型/划分 | 完整实测指标 | 结论 |
| --- | --- | --- |
| YOLACT valid | AP50:95=0，AP50=0，匹配IoU=0 | 失败 |
| YOLACT test | AP50:95=0，AP50=0，匹配IoU=0 | 失败 |
| VisTR valid | IoU=0.42035，Dice=0.57856，IoU50 recall=0.24320 | 未达标 |
| VisTR test | IoU=0.43056，Dice=0.59168，IoU50 recall=0.27628 | 未达标 |
| ReID 50cm→20cm | Top-1=0.12989，Top-3=0.30367 | 跨会话明显过拟合 |
| DLC公开pose | train=12.70px，test=12.94px，p-cutoff test=9.94px | 差于Source Data全数据约7.44px |

YOLACT同协议作者checkpoint控制实验状态0：作者100k权重在同一valid集得到AP50:95
`0.28439`、AP50 `0.67361`、匹配IoU `0.52864`，排除评价器和类别ID错误。当前10k
权重虽然在331帧导出2,420个候选，但候选分数、RLE面积和bbox全部为0；mask loss从
前100次均值5.87到末100次5.80几乎不降，MaskIoU loss最终为0。当前训练是ImageNet
骨干+随机任务头，只执行10k步，且迁移入口漏掉官方前500步LR warmup、不会保留每个
迭代checkpoint，也没有valid选优。下一操作先忠实补齐这三点并进行短程断点/学习率/
评价回归，随后跑100k（必要时150k）长预算；不能从这个空mask checkpoint继续制造
YOLACT伪标签。

## 10. 训练忠实性修复、VisTR门禁与新长任务（2026-07-18）

YOLACT已补齐官方前500步warmup、每步实际LR记录和按iteration保留checkpoint。GPU
三步从初始化到内部恢复回归状态0，LR为`1e-4/1.018e-4/1.036e-4`，三个270MB断点
均实际加载通过。修正后的100k训练使用全量33,051帧COCO转换集，从ImageNet骨干重新
初始化任务头，每10k保存，主PID`2048411`、资源PID`2048418`；23:10首次巡检到100
步，GPU 100%、项目显存约8.95GB。日志与输出为：

```text
/mnt/nas/rat_analyze/SBeA/logs/yolact_full_100k_20260718.{pid,status,wrapper.log,train.log}
/mnt/nas/rat_analyze/SBeA/outputs/experiments/yolact_full_100k_20260718/
```

VisTR早期batch=8补丁已被真实等价测试否决：batch=2相对逐样本发布版mask logit差
0.07748、loss差0.17944、梯度差1.04213，因此retry2 checkpoint不再作为忠实训练
候选。默认兼容层改为GPU逐clip发布版forward后，batch1/batch2所有输出逐值相同、
loss最大差1.19e-7、331个梯度参数全部比较且batch2最大差1.75e-4，状态0。正式长
训练优先采用作者checkpoint args中的batch=1；保留批接口是为数据加载/工程兼容，
不是继续使用已否决的内部向量化。

作者epoch14同协议valid参考为IoU 0.54942、Dice 0.67454、IoU50 recall 0.79003、
匹配面积比中位数1.18951、空mask 8；test对应0.61192/0.75173/0.88739。当前无效
候选valid为0.42035/0.57856/0.24320、面积中位数1.94106。新增门禁只用valid：前三
项必须达到作者，面积相对偏差<=20%，空mask<=8；作者自对照正例0、当前负例2。两者
置信度>=0.99比例都为100%，不会再把饱和置信度当几何质量。

## 11. 3D失败诊断契约与当前巡检（2026-07-18）

重建入口现在支持显式保存质量失败诊断，但绝不把失败伪装成成功。启用
`--diagnostic-output-on-quality-failure`后，质量门禁失败会写出带
`success=false`、`quality_passed=false`的MAT/NPZ/JSON，再保持非零退出。9帧真实
正例在100 px门限下平均重投影误差为`13.3245 px`、状态0；同一数据在`1e-6 px`
故意失败门限下状态1，四项诊断文件均非空。默认未启用该开关时仍按原严格契约在失败
点停止。

```text
/mnt/nas/rat_analyze/SBeA/logs/reconstruction_diagnostic_contract_{pass,fail}_20260718.{log,status}
/mnt/nas/rat_analyze/SBeA/outputs/regression/reconstruction_diagnostic_contract_20260718/
```

23:16:28 CST巡检YOLACT 100k任务到`1,980/100,000`，主PID 2048411和资源PID
2048418存活；GPU利用率99%、显存9,011MiB、功耗327.58W、温度65C。状态文件未产生，
因此仍是运行中。下一步先完成100k、逐10k checkpoint只按valid选优，再对选中模型做
一次test；随后才进入YOLACT伪标签复核、COCA和忠实VisTR长训练闭环。

## 12. 自动选模、2×2重建消融和可恢复VisTR训练（2026-07-18）

YOLACT valid-only选优已经实现并通过正负回归。100k训练每10k断点将与作者100k在同一
valid集比较AP50:95、AP50、匹配IoU和IoU50召回；未达到作者四项门禁时状态2且不运行
test，达到后才对选中候选运行一次test。自动守护PID为`2054509`。另有PID `2058911`
等待首个10k断点做早期valid探针，明确不使用test，也不因探针失败终止100k训练。
23:35实测训练到`7,460/100,000`，显存约8,960MiB，近期mask loss已经降到约
`1.02–2.30`，但必须以10k可见mask和AP结果判断，不能只看loss。

900帧四组作者/当前VisTR×作者/当前DLC消融的输入预检已状态0：视频、分割JSON和已有
姿态使用完整SHA-256确认内容，shape固定`(900,2,16,3)`且NaN为0。正式任务排在YOLACT
评价之后，等待PID为`2057716`；输出包括四个姿态叠加视频、每组MAT/NPZ/JSON、最差
重投影帧图片、指标CSV和2×2总览图。质量失败组合保留诊断但整体返回非零。

VisTR训练入口不再覆盖单一checkpoint：每轮保留命名断点，并保存训练历史、累计耗时、
采样器/worker生成器及Python/NumPy/Torch/CUDA RNG状态。缺这些字段的旧断点拒绝精确
恢复。断点契约和valid-only选优规则均已在本地与服务器通过纯Python回归；真实GPU
训练仍必须等YOLACT→复核→COCA数据闭环完成后启动。

## 13. YOLACT 10k已超过作者控制及ReID三协议修复（2026-07-19）

10k早期探针retry1实际读取`checkpoint_iteration_0010000.pth`并状态0；attempt1因等待
错误的6位文件名而被明确终止，日志未覆盖。候选和作者在同一331帧valid集的结果为：

```text
候选10k：AP50:95=0.655412，AP50=0.930580，AP75=0.808722，
          mask IoU=0.795500，IoU50 recall=0.933535
作者100k：AP50:95=0.284386，AP50=0.673609，AP75=0.121766，
           mask IoU=0.528636，IoU50 recall=0.696375
```

人工检查候选/作者1,440×1,440叠图，候选轮廓优势可见；报告和哈希已快照到
`evaluation_checkpoint_selection/early_probe_10k/`。探针未运行test。与训练并发评价
显存峰值12,674MiB且训练未中断；100k继续以防后续断点继续改善，最终仍只按valid选模。

ReID已新增50cm和20cm两套同会话80/20时间协议，每套10身份、7,200训练图、1,800验证
图、零重叠和边界拼图。由于公开视频只有30秒，协议明确是24秒/6秒而不是论文4分钟/
1分钟。原入口全参数随机初始化已改为可审计的ImageNet B4骨干+随机10类头模式；官方
ImageNet文件77,999,237字节且完整SHA-256为
`6ed6700e361e3878dc53f285f3df4abf9f39f6da23545cac065b7dc9467a8959`，骨干逐张量加载和
身份头未覆盖测试状态0。

三套ReID正式训练排在四组消融后，等待PID `2071872`。50cm时间、20cm时间和50→20cm
跨会话各训练30轮并同时评价候选/作者checkpoint，输出混淆矩阵、错误样本图、资源曲线
和协议总览；时间协议要求宏平均Top-1达到0.83256，所有候选还必须不低于作者同协议
控制。质量不达标时返回2，不用高相似度时间切分结果覆盖跨会话失败。

### 2026-07-19 00:04实时验收点

YOLACT公开全量训练实测到16,020/100,000，RTX 4090 D为100%利用率、9,011MiB显存、
332.45W和68摄氏度；10k断点271,469,994字节。主训练、资源监控、最终断点选优、四路
3D消融和ReID三协议守护进程均存活。按当前速度估算100k约在04:50--05:00完成，最终
耗时以后续机器生成摘要为准。

当前不能宣称公开数据“从初始训练到最终行为聚类”已经完成：已完成官方checkpoint基线
和Python核心模块验证，正在完成新分割模型；正式VisTR、无泄漏DLC、ReID、选优模型全量
3D以及最终行为链仍待运行。每阶段继续强制输出可直接查看的叠加图、曲线、混淆矩阵或
视频，并把失败状态、命令、日志、耗时、资源和修复写入复现文档。

### DLC无泄漏正式协议已排队

公开14,400张crop现按相机隔离：camera-1/2/3训练10,800张，camera-4外部留出3,600张，
manifest路径重叠0，训练config中camera-4计数0。DLC内部9,720/1,080只用于训练和选模；
选定快照后才对camera-4评价候选与作者模型。划分拼图已人工复核并修复过长标题。

标准ResNet-50 TensorFlow v1骨干已由Reader读取269变量，文件102,500,712字节、SHA-256
为`88a21e68ccc2bb9d82be6b09493db849b29b2cc8fd3d4971e179320dd8973817`。完整任务按官方
学习率计划训练到1,030,000步，输出全快照内部误差曲线、相机4预测/误差/叠图、作者同集
控制和资源报告。公开标签并非论文人工真值，7.44px只作非同协议参考。

守护PID `2083663`已等待ReID释放GPU；00:25时YOLACT到22,000/100,000，五层GPU任务链
均存活。DLC日志为`/mnt/nas/rat_analyze/SBeA/logs/dlc_camera_holdout_full_20260719.log`。

### VisTR正式训练已改为论文/发布初始化

作者checkpoint参数证实训练为batch 1、30 epochs，并从`384_coco_r101.pth`加载除分类/
query头外的通用VisTR权重；旧2轮任务的ImageNet-only加无效batch8不是忠实基线。官方
Google Drive R101文件现已上传NAS：304,938,018字节，SHA-256为
`1091c790222f6e3687c30853aa8fda540c9693d3837fc52c2d9c09d57e48265c`。

真实目标模型审计为745源张量、738逐值加载、3任务头重置、4旧mask键忽略、20个新SBeA
目标张量随机、非有限值0，并输出已人工查看的柱状图。30轮守护PID `2092737`等待DLC；
每轮保存断点和训练曲线，valid逐epoch对作者epoch14选优，valid不通过则拒绝test。
00:46时YOLACT到28,300步，六层进程均存活，NAS余量8.1TB。

### 2026-07-19 00:50实时状态

SSH复核显示YOLACT到29,400/100,000，GPU利用率93%、显存9,011 MiB、68摄氏度、
330.40 W；10k与20k断点均已完整落盘。主训练、资源监控、断点选优、四路3D消融、
ReID、DLC和VisTR七个PID全部存活。所有最终`.status`仍未生成，表示对应任务尚未完成，
不是可验收成功。公开全量链仍处于第一项正式长训，后续严格按上游状态串行启动。

### 最终选模到端到端自动衔接（2026-07-19 01:04）

已实现并在本地/服务器通过“正例1、门禁拒绝3、权重篡改拒绝1”的配置物化测试。最终
配置只接受通过valid-only/外部留出/跨会话门禁的VisTR、DLC和ReID；YOLACT独立精度门禁
同样必须通过，但不伪称为最终VisTR后端。模型、训练摘要、评价和可视化均记录哈希，最终
审计重新计算。配置强制NaN=0、平均/95分位重投影误差<=50/100px、身份交换<=2，所有
阶段必须有可解码图片或视频。

自动任务PID `2101989`正在等待最后的VisTR状态。若任一模型未达精度门禁，它会非零停止
并保留诊断；全部通过后才运行900帧四视角Python推理、带身份3D、行为链、媒体解码和
最终效果报告。

### 行为稳定性与01:26实时状态

公开27,000帧行为链已经迁移并生成`2012×2012`官方DTAK、7簇和24条图谱边；同seed
重复完全一致，但seed 42/43的逐帧ARI为0.549662、NMI为0.688226、最终转移边界F1为
0.780031，严格门禁状态2。官方MATLAB的UMAP/密度/watershed流程本身未固定seed。
因此保留单seed忠实基线，同时增加不替换DTAK的共聚类扩展。五seed实测平均成员ARI
0.766143，但最差留一ARI 0.868949<0.9，状态2；时间线、共指派热图和图谱均真实生成并
人工查看。没有降低门限，现正扩展到seed 42--50九成员复测。

`behavior_consensus`已接入统一runner、配置校验、成员级SHA断点续跑、可视化和可选最终
审计。900帧真实集成测试完成6个阶段计算，84.42秒、峰值RSS 1,490,056KiB；最差留一
ARI仅0.736410并按预期返回2。这证明30秒片段不适合作为稳定行为分类验收，所以该可选
长记录增强不会被强塞进900帧视觉/3D选中模型主链。

01:42时YOLACT全量训练到44,600/100,000，RTX 4090 D持续满载训练；其余
长训按质量依赖排队，最终选中模型守护PID `2101989`仍在等待。当前不能宣称“从初始训练
到最终聚类已经验收完成”。

### 2026-07-19 01:56状态：九成员共识仍未过严格门禁

seed 42--50九成员27,000帧行为共识已结束：自动中位数8簇方案平均成员ARI为0.714965，
最差留一ARI为0.891439；随后按单seed簇数众数显式固定9簇的消融耗时5分12.39秒、峰值
RSS 877,724KiB，得到37条图谱边，但最差留一ARI降至0.884521。两者都低于预先固定的
0.9门限并返回状态2；图片、图谱、矩阵和失败日志全部保留，没有降低门限或挑选结果。

该实验说明继续增加seed或改变簇数不是足够的精度解释。下一步转向作者公开PAIR-R24M
监督标签和论文Fig.4 Source Data，精确复现上层14类`0.77±0.16`及下层405类的聚类纯度
统计，再判断Python Mapper是否达到论文口径。此项尚未验收。

同一时刻YOLACT为48,480/100,000，RTX 4090 D利用率100%、显存9,011MiB；10k--40k
断点均已保存。ReID、DLC、VisTR和最终选中模型全链继续按依赖等待，不能记为已完成。

### 2026-07-19 23:10状态：论文行为纯度通过，YOLACT通过，ReID未通过

PAIR-R24M公开86,819段监督评价已经完整运行。Python按官方`fig4_V3.m`得到上层14类
`0.7668849±0.1562016`，四舍五入等于论文`0.77±0.16`；下层26×405矩阵与Nature
Fig.4 Source Data逐元素最大误差`5.55e-16`。四个纯度CSV、直方图CSV、JSON和ASCII
总览PNG位于`outputs/official_full/pairr24m_purity_20260719/`，图片已人工检查。

YOLACT 100k状态0，耗时5:43:08；valid-only从10个断点选中70k，AP50:95/AP50/
mask-IoU/IoU50-recall为`0.726486/0.950479/0.840081/0.953172`，均高于作者控制。

ReID三协议状态2：50cm时间、20cm时间、跨会话Top-1分别为`0.366667/0.565556/
0.149556`，作者同集控制为`0.986111/0.208889/0.239444`。类别映射、ImageNet骨干加载、
样本计数和混淆矩阵均有效，失败来自明显过拟合。训练器已增加分组学习率、冻结骨干、
关闭多视角横翻和label smoothing，三组修复实验排在VisTR后运行。DLC当前状态1且尚未
完成长训；VisTR已到17/30轮。最终带身份3D和行为链仍未达到验收条件。

### 2026-07-20修复模型串行链

VisTR于00:07保存第18/30轮断点，仍使用单张RTX 4090 D训练。首轮ReID和DLC报告不能再
作为最终模型来源：ReID过拟合状态2，DLC因TensorFlow CUDA库路径状态1。新链严格串行：

```text
VisTR 30轮+valid选模
  -> ReID三组50cm valid消融
  -> 选中同一checkpoint一次性评价20cm跨会话
  -> DLC 1,030,000步+内部选模+camera-4一次性评价
  -> 选中VisTR/DLC生成900帧分割与2D姿态
  -> 作者/候选VisTR x 作者/候选DLC四路3D消融
  -> 修复模型900帧完整Python E2E和最终审计
```

相应守护PID和日志为：

```text
2655380  logs/reid_repair_ablation_20260719.log
2660978  logs/reid_repair_finalize_20260719.log
2633939  logs/dlc_camera_holdout_cuda_repair_after_reid_20260719.log
2638437  logs/rec11_vistr_dlc_2x2_repaired_20260720.log
2639720  logs/official_selected_repaired_full_e2e_20260720.log
```

所有路径都以`/mnt/nas/rat_analyze/SBeA/`为根。任务未结束时`.status`不存在；0表示完整门禁
通过，2表示算法运行完成但质量未通过，1/3表示运行或输入失败，75表示仅重排且未执行训练。

作者两份ReID训练CSV已独立审计：均为60轮、72,000张train/18,016张valid；50cm/20cm
最佳valid Top-1为`0.837034/0.956816`。公开单鼠视频仅30秒，当前manifest只有
7,200/1,800张train/valid，约作者规模十分之一。ReID修复因此按60轮执行，硬门禁为论文
`0.83256`及作者50cm CSV `0.837034`；作者大训练集checkpoint在公开6秒短片的0.986111
仅作诊断。20cm跨会话仍严格在50cm valid选模后评价一次。

`run_repaired_selected_full_e2e.sh`只接受新ReID的valid-only选模报告和一次性跨会话报告，
不会从旧三协议目录偷偷选模型。最终配置物化器的新旧两种报告格式都已通过回归测试，且会
拒绝跨会话数据参与选模、报告checkpoint与实际评价checkpoint不一致、模型被同路径覆盖或
缺少可解码图片。消融输入配置只运行`preflight/sync_check/segmentation/pose2d`，用于解除
四路3D诊断与最终门禁之间的依赖循环，不会冒充最终端到端结果。
