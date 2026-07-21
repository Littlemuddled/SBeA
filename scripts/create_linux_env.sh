#!/usr/bin/env bash
set -Eeuo pipefail

# 默认值对应本次复现服务器；也允许部署到其他 Linux 主机时显式覆盖。
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${SBEA_CODE_ROOT:-$(cd -- "$SCRIPT_DIR/.." && pwd)}"
NAS_ROOT="${SBEA_DATA_ROOT:-/mnt/nas/rat_analyze/SBeA}"
CONDA_BIN="${CONDA_BIN:-/home/miniconda3/bin/conda}"
ENV_FILE="$REPO_ROOT/SBeA_tracker/SBeA-Windows-main/environment-linux.yml"

export CONDA_PKGS_DIRS="$NAS_ROOT/cache/conda_pkgs"
export PIP_CACHE_DIR="$NAS_ROOT/cache/pip"
export TMPDIR="$NAS_ROOT/tmp"

mkdir -p "$CONDA_PKGS_DIRS" "$PIP_CACHE_DIR" "$TMPDIR" "$NAS_ROOT/logs"

if "$CONDA_BIN" env list | awk '{print $1}' | grep -qx sbea; then
  echo "Conda environment 'sbea' already exists; refusing to overwrite it."
  exit 2
fi

echo "Creating sbea from $ENV_FILE"
"$CONDA_BIN" env create --file "$ENV_FILE"

# 使用环境内CUDA 11.7编译器，与官方PyTorch 1.13.1的torch.version.cuda一致。
# 服务器系统CUDA 13.0只作为驱动侧工具存在，不能拿来编译这套旧扩展。
ENV_PREFIX="$($CONDA_BIN run -n sbea python -c 'import sys; print(sys.prefix)')"
"$CONDA_BIN" env config vars set -n sbea \
  CUDA_HOME="$ENV_PREFIX" \
  LD_LIBRARY_PATH="$ENV_PREFIX/lib:$ENV_PREFIX/lib/python3.9/site-packages/torch/lib"

echo "Installing the repository in editable mode without changing CUDA dependencies"
"$CONDA_BIN" run --no-capture-output -n sbea \
  python -m pip install --no-deps --editable "$REPO_ROOT"

echo "Running strict environment diagnostics"
set +e
"$CONDA_BIN" run --no-capture-output -n sbea \
  python "$REPO_ROOT/scripts/check_environment.py"
status=$?
set -e
echo "Environment diagnostic exit code: $status"
exit "$status"
