# 安装与环境

## 服务器要求

- Linux x86_64
- NVIDIA GPU，建议 24 GB 以上显存
- 可用的 NVIDIA 驱动、CUDA 编译器和 GCC/G++
- Conda 或兼容环境管理器
- 数据盘挂载到 `/mnt/nas/rat_analyze/SBeA`

当前服务器使用 Conda 环境 `sbea`，不要向 `base` 安装项目依赖。

## 目录

```bash
mkdir -p /mnt/nas/rat_analyze/SBeA/{data,models,cache,outputs,logs,tmp}
cd /home/wk_workspace/code/SBeA
```

## 创建环境

项目保持 Python 3.9 以及已经验证的 PyTorch、TensorFlow、DeepLabCut 版本。重新部署
时先导出当前服务器锁定环境，不要直接升级深度学习框架：

```bash
conda create -n sbea python=3.9 -y
conda activate sbea
python -m pip install --upgrade "pip<24" "setuptools==65.5.0" wheel
```

随后按服务器已有环境锁定文件安装 PyTorch、torchvision、TensorFlow 2.10、
DeepLabCut 2.2.3、OpenCV、NumPy、SciPy、h5py、pycocotools、Numba、UMAP 和
EfficientNet。安装项目本身时不让 pip 擅自替换这些包：

```bash
python -m pip install -e . --no-deps
```

`training/` 不进入 wheel，但在源码根目录运行 `scripts/train.py` 时可以正常导入。

## CUDA 扩展

VisTR 和 YOLACT++ 使用两个不同的可变形卷积扩展。必须在 `sbea` 环境、服务器
CUDA 和目标 GPU 驱动上分别编译：

```bash
cd /home/wk_workspace/code/SBeA

python scripts/check_environment.py \
  --build-extensions \
  --jobs 8 \
  --build-log-dir /mnt/nas/rat_analyze/SBeA/logs/cuda_extensions
```

编译后应能导入：

```bash
python - <<'PY'
import sbea.models.vistr.models.dcn._C
import sbea.models.yolact.dcn._ext
print("CUDA extensions: OK")
PY
```

不要复制其他 Python、PyTorch 或 CUDA 版本编译出的 `.so`。

## TensorFlow GPU 动态库

TensorFlow 2.10 与 PyTorch 共存时，运行 DeepLabCut 前需要让动态链接器找到 Conda
和 PyTorch 的 CUDA 库：

```bash
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$CONDA_PREFIX/lib/python3.9/site-packages/torch/lib:${LD_LIBRARY_PATH:-}"
```

统一训练和推理入口会为 DLC 子进程补充这些目录，但首次部署仍应单独验证。

## 严格环境检查

```bash
python scripts/check_environment.py \
  | tee /mnt/nas/rat_analyze/SBeA/logs/environment_check.jsonl
```

检查内容包括：

- PyTorch 和 TensorFlow 是否都识别 GPU。
- torchvision、OpenCV、DeepLabCut、SciPy、h5py 和 UMAP 是否可导入。
- `sbea` 与顶层 `training` 是否可导入。
- VisTR/YOLACT++ 模型及两个 CUDA 扩展是否可导入。

任意必检项失败都会返回非零状态。

## 安装验证

```bash
python -m compileall -q sbea training scripts tests
python scripts/run_pipeline.py --help
python scripts/train.py --help
python scripts/evaluate.py --help
python scripts/run_pipeline.py \
  --config configs/public_rec11.yaml \
  --validate-only
```

正式运行前再执行公开数据端到端回归，不能用 `--skip-input-existence-check` 代替真实
文件检查。
