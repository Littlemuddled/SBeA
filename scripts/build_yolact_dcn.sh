#!/usr/bin/env bash
set -o pipefail

REPO_ROOT="${1:-/home/wk_workspace/code/SBeA}"
STORAGE_ROOT="${2:-/mnt/nas/rat_analyze/SBeA}"
LOG_PATH="${STORAGE_ROOT}/logs/build_yolact_dcn.log"
STATUS_PATH="${STORAGE_ROOT}/logs/build_yolact_dcn.status"

mkdir -p "${STORAGE_ROOT}/logs"
rm -f "${STATUS_PATH}"
source /home/miniconda3/etc/profile.d/conda.sh
conda activate sbea
export CUDA_HOME="${CONDA_PREFIX}"
export MAX_JOBS="${MAX_JOBS:-4}"
cd "${REPO_ROOT}/SBeA_tracker/SBeA-Windows-main/SocialBehaviorAtlas/train_utils/yolact/external/DCNv2"

python setup.py build_ext --inplace >"${LOG_PATH}" 2>&1
exit_code=$?
printf '%s\n' "${exit_code}" >"${STATUS_PATH}"
exit "${exit_code}"
