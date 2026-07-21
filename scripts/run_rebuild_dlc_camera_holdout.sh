#!/usr/bin/env bash
set -euo pipefail

# NAS上旧DLC工程出现mode=000时，从仍可读的作者公开视频和CSV重建独立工程。
# 本脚本不修改旧目录；公共crop工程和相机留出工程都写入带日期的新目录。
REPO_ROOT="${SBEA_CODE_ROOT:-/home/wk_workspace/code/SBeA}"
DATA_ROOT="${SBEA_DATA_ROOT:-/mnt/nas/rat_analyze/SBeA}"
PYTHON="${SBEA_PYTHON:-/home/miniconda3/envs/sbea/bin/python}"
SOURCE_ROOT="$DATA_ROOT/data/official_full/extracted/SM_fig1_data/gt_data"
PUBLIC_PARENT="$DATA_ROOT/data/official_full/prepared/dlc_rebuilt_20260720"
HOLDOUT_ROOT="$DATA_ROOT/data/official_full/prepared/dlc_camera_holdout_rebuilt_20260720"
STATUS="$DATA_ROOT/logs/dlc_camera_holdout_rebuild_20260720.status"
LOG="$DATA_ROOT/logs/dlc_camera_holdout_rebuild_20260720.log"

finish() {
  local code=$?
  printf '%s\n' "$code" > "$STATUS.tmp"
  mv "$STATUS.tmp" "$STATUS"
}
trap finish EXIT
trap 'exit 143' TERM
trap 'exit 130' INT

cd "$REPO_ROOT"
mkdir -p "$PUBLIC_PARENT" "$HOLDOUT_ROOT" "$(dirname "$STATUS")"
rm -f "$STATUS"
exec >> "$LOG" 2>&1

# 数据集构建不需要GPU，显式隐藏设备，避免与正在运行的VisTR共享CUDA上下文。
export CUDA_VISIBLE_DEVICES=""
printf 'dlc_rebuild_started=%s source=%s\n' "$(date --iso-8601=seconds)" "$SOURCE_ROOT"
/usr/bin/time -v "$PYTHON" scripts/prepare_official_dlc_project.py \
  --source-root "$SOURCE_ROOT" --output-root "$PUBLIC_PARENT" \
  --project-name sbea_public_pose_rebuilt --scorer sbea_public \
  --crop-size 320 --training-fraction 0.8 --likelihood-threshold 0.5 \
  --margin-fraction 0.25 --create-training-dataset

mapfile -t configs < <(find "$PUBLIC_PARENT" -mindepth 2 -maxdepth 2 \
  -type f -name config.yaml -print)
if [[ "${#configs[@]}" != "1" ]]; then
  printf 'expected_one_rebuilt_dlc_config found=%s\n' "${#configs[@]}"
  exit 3
fi
SOURCE_CONFIG="${configs[0]}"
SOURCE_PROJECT="$(dirname "$SOURCE_CONFIG")"
printf 'rebuilt_dlc_source_project=%s\n' "$SOURCE_PROJECT"

/usr/bin/time -v "$PYTHON" scripts/build_dlc_camera_holdout_project.py \
  --source-config "$SOURCE_CONFIG" --output-root "$HOLDOUT_ROOT" \
  --training-cameras \
  valid_seg-1-mouse-day1-camera-1,valid_seg-1-mouse-day1-camera-2,valid_seg-1-mouse-day1-camera-3 \
  --holdout-camera valid_seg-1-mouse-day1-camera-4 \
  --training-fraction 0.9 --create-training-dataset

printf '%s\n' "$SOURCE_PROJECT" > "$HOLDOUT_ROOT/source_project_root.txt"
printf 'dlc_rebuild_finished=%s source_project=%s holdout=%s\n' \
  "$(date --iso-8601=seconds)" "$SOURCE_PROJECT" "$HOLDOUT_ROOT"
