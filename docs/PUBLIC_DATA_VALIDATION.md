# 公开数据验收

## 数据范围

- 4 个同步相机视角
- 每路 30 秒
- 30 FPS，共 900 帧
- 2 只鼠
- 每只鼠 16 个关键点

配置文件为 `configs/public_rec11.yaml`。NAS 上保留的验收结果通过稳定别名访问：

```text
/mnt/nas/rat_analyze/SBeA/outputs/public_rec11_accepted/
```

## 已生成产物

```text
stages/segmentation/       rawresult.json、correctedresult.json、掩码视频
stages/pose2d/             关键点 NPZ/CSV、二维姿态视频
stages/reconstruction/     raw3d.mat、rot3d.mat、id3d.mat、三维骨架视频
stages/identity/           predid.csv、corrpredid.csv、身份叠加视频
stages/quality_report/     重投影、跳跃、骨长和身份质量报告
stages/behavior_l1/        一级行为切分及时间线
stages/behavior_l2_aca/    二级行为切片
stages/behavior_map/       DTAK、UMAP、聚类和转移图
stages/behavior_consensus/ 共识聚类
stages/behavior_review_videos/ 行为命名视频和 HTML 索引
```

最终结果包含 86 个 L2 行为切片、`86 x 86` DTAK 矩阵和 3 个粗粒度无监督
行为簇。三个簇分别包含 47、13 和 26 个切片。共识聚类种子为
`43,44,46,47,48,49,50`，最低留一法 ARI 为 `0.9243124921174344`。

行为审阅入口：

```text
/mnt/nas/rat_analyze/SBeA/outputs/public_rec11_accepted/stages/behavior_review_videos/review_index.html
/mnt/nas/rat_analyze/SBeA/outputs/public_rec11_accepted/stages/behavior_review_videos/review_index.csv
```

其中有 86 个 `module_*.mp4` 和 3 个 `cluster_*_montage.mp4`。CSV 预留
`suggested_behavior_name` 与 `notes` 字段，供人工命名。

## 质量结论

最终端到端审计状态为 0，配置中的质量门禁全部通过。YOLACT 分割和有效 ReID
结果较强，但不能声称所有 VisTR、DLC 和行为指标都达到论文数值。严格行为纯度
复核约为 `0.77 ± 0.16`；论文数值与当前公开测试协议、模型权重和数据划分并非完全
相同，因此报告中必须保留这一限制。

三维结果的实测指标如下：

| 指标 | 实测值 |
| --- | ---: |
| `id3d` 形状 | `900 x 96` (`2 x 16 x 3`) |
| NaN/Inf | `0` |
| 平均重投影误差 | `13.6034 px` |
| 重投影误差中位数 | `10.2870 px` |
| 重投影误差 P95 | `35.7376 px` |
| 平均有效相机数/点 | `3.7324` |
| 身份切换帧 | `1`（第 329 帧） |

行为结果为 86 个切片、3 个共识簇，簇大小分别为 `47 / 13 / 26`。最低留一
种子共识 ARI 为 `0.9243124921174344`。这里的簇是无监督类别，需要通过审阅视频
人工命名，不能直接等同于论文中的行为标签。

## 最终工程验收

2026-07-21 在服务器完成最终纯 Python 工程回归：

- Python `3.9.15`、PyTorch `1.13.1`、torchvision `0.14.1`。
- TensorFlow `2.10.0`、DeepLabCut `2.2.3`、OpenCV `4.7.0`。
- VisTR 和 YOLACT++ 两个 CUDA 扩展均以 Conda 环境 CUDA `11.7` 重新编译并导入。
- 单元测试 `12/12` 通过，自包含集成测试 `24/24` 通过。
- 13 个阶段共 34 个验收媒体：24 张图片、10 个视频，全部真实解码通过。
- VisTR 和 ReID 权重严格加载，无缺失或多余参数；DLC checkpoint 三个文件及关键
  TensorFlow 张量均验证存在。
- 模型清单共 5 个制品，文件大小和 SHA-256 全部匹配。

环境检查唯一失败项为 PyTorch 创建 CUDA 张量时 OOM。检查时 RTX 4090 D 的
49140 MiB 显存被 `/app/rat_app.bin`（约 7.6 GiB）和 `VLLM::EngineCore`
（约 40.5 GiB）占用，因此没有终止这些既有服务，也没有伪造 GPU 复核成功。
本次保留的端到端结果本身记录的运行设备为 `cuda:0`。

完整日志位于：

```text
/mnt/nas/rat_analyze/SBeA/logs/python_project_environment_check_20260721.jsonl
/mnt/nas/rat_analyze/SBeA/logs/python_project_cuda_build_20260721/
/mnt/nas/rat_analyze/SBeA/logs/public_rec11_python_project_validation/
```

最终模型及来源材料位于：

```text
/mnt/nas/rat_analyze/SBeA/models/public/model_manifest.json
/mnt/nas/rat_analyze/SBeA/models/public/provenance/
```

## 数据盘整理

2026-07-21 按固定白名单清理了历史缓存、重复实验、诊断输出和旧日志，共删除
`86,398,939,829` 字节。没有删除公开数据、最终模型或最终验收输出。清理后 NAS
盘点如下：

| 目录 | 字节数 | 文件数 |
| --- | ---: | ---: |
| `data/` | `45,278,092,053` | `112,586` |
| `models/` | `3,436,818,929` | `37` |
| `outputs/` | `323,729,264` | `367` |
| `logs/` | `157,426` | `9` |
| `cache/` | `0` | `0` |
| `tmp/` | `0` | `0` |

`outputs/` 只保留真实结果目录和稳定别名 `public_rec11_accepted`。最终共识未采用的
`seed_52` 和 `seed_55` 已删除，采用的 7 个种子均保留。

## 重新运行

```bash
conda activate sbea
cd /home/wk_workspace/code/SBeA

python scripts/run_monitored.py \
  --project-root /home/wk_workspace/code/SBeA \
  --config configs/public_rec11.yaml \
  --output-root /mnt/nas/rat_analyze/SBeA/outputs/public_rec11 \
  --device cuda:0
```

资源采样、阶段日志、配置指纹和输出状态会写入本次输出目录。已有成功阶段只有在
输入指纹和产物契约仍一致时才允许断点恢复。
