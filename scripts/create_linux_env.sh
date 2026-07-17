#!/usr/bin/env bash
set -Eeuo pipefail

REPO_ROOT="/home/wk_workspace/code/SBeA"
NAS_ROOT="/mnt/nas/rat_analyze/SBeA"
CONDA_BIN="/home/miniconda3/bin/conda"
ENV_FILE="$REPO_ROOT/SBeA_tracker/SBeA-Windows-main/environment-linux.yml"

export CONDA_PKGS_DIRS="$NAS_ROOT/cache/conda_pkgs"
export PIP_CACHE_DIR="$NAS_ROOT/cache/pip"
export TMPDIR="$NAS_ROOT/tmp"
export CUDA_HOME="/usr/local/cuda-13.0"

mkdir -p "$CONDA_PKGS_DIRS" "$PIP_CACHE_DIR" "$TMPDIR" "$NAS_ROOT/logs"

if "$CONDA_BIN" env list | awk '{print $1}' | grep -qx sbea; then
  echo "Conda environment 'sbea' already exists; refusing to overwrite it."
  exit 2
fi

echo "Creating sbea from $ENV_FILE"
"$CONDA_BIN" env create --file "$ENV_FILE"

echo "Running strict environment diagnostics"
set +e
"$CONDA_BIN" run --no-capture-output -n sbea \
  python "$REPO_ROOT/scripts/check_environment.py"
status=$?
set -e
echo "Environment diagnostic exit code: $status"
exit "$status"
