#!/usr/bin/env bash
set -Eeuo pipefail

# 全量公开数据准备任务：等待 CRC 解压成功后再开始，任一阶段失败即停止并保留日志。
REPO_ROOT="${SBEA_CODE_ROOT:-/home/wk_workspace/code/SBeA}"
DATA_ROOT="${SBEA_DATA_ROOT:-/mnt/nas/rat_analyze/SBeA}"
CONDA_BIN="${CONDA_BIN:-/home/miniconda3/bin/conda}"
EXTRACT_STATUS="$DATA_ROOT/logs/extract_official_full_20260718.status"
EXTRACTED="$DATA_ROOT/data/official_full/extracted"
PREPARED="$DATA_ROOT/data/official_full/prepared"
VIS_ROOT="$EXTRACTED/SM_fig1_data/SBM-VIS-VIStR-12"
IDENTITY_ROOT="$EXTRACTED/fig3_data/identification"
POSE_ROOT="$EXTRACTED/SM_fig1_data/gt_data"
STATUS="${SBEA_PREPARE_STATUS:-$DATA_ROOT/logs/prepare_official_full_20260718.status}"

finish() {
  local code=$?
  printf '%s\n' "$code" > "$STATUS"
}
trap finish EXIT

cd "$REPO_ROOT"
printf 'waiting_for_crc_extraction=%s\n' "$EXTRACT_STATUS"
while [[ ! -f "$EXTRACT_STATUS" ]] || [[ "$(<"$EXTRACT_STATUS")" != "0" ]]; do
  if [[ -f "$EXTRACT_STATUS" ]] && [[ "$(<"$EXTRACT_STATUS")" != "0" ]]; then
    printf 'extraction_failed_status=%s\n' "$(<"$EXTRACT_STATUS")" >&2
    exit 2
  fi
  sleep 60
done

printf 'prepare_started=%s\n' "$(date --iso-8601=seconds)"
mkdir -p "$PREPARED/segmentation" "$PREPARED/reid" "$PREPARED/dlc"

# YOLACT 复用公开 JPG，只生成逐帧 COCO JSON 和掩码叠加拼图。
"$CONDA_BIN" run --no-capture-output -n sbea \
  python scripts/convert_official_ytvis_to_coco.py \
  --dataset-root "$VIS_ROOT" \
  --output-root "$PREPARED/segmentation/coco_annotations"
for split in train valid test; do
  target="$VIS_ROOT/$split"
  link="$PREPARED/segmentation/$split"
  if [[ -L "$link" ]]; then
    [[ "$(readlink -f "$link")" == "$(readlink -f "$target")" ]] || {
      printf 'unexpected_existing_link=%s\n' "$link" >&2
      exit 3
    }
  elif [[ -e "$link" ]]; then
    printf 'refusing_to_replace_existing_path=%s\n' "$link" >&2
    exit 3
  else
    ln -s "$target" "$link"
  fi
done

# 50 cm 与 20 cm 是不同公开会话，分别作为训练和验证，阻断原视频泄漏。
"$CONDA_BIN" run --no-capture-output -n sbea \
  python scripts/prepare_official_reid_dataset.py \
  --train-root "$IDENTITY_ROOT/oft_50cm_id" \
  --validation-root "$IDENTITY_ROOT/oft_20cm_id" \
  --output-root "$PREPARED/reid" \
  --image-size 224 \
  --frame-stride 1
"$CONDA_BIN" run --no-capture-output -n sbea \
  python scripts/build_reid_manifest.py \
  --source-root "$PREPARED/reid" \
  --output "$PREPARED/reid/manifest.csv"

# 作者未发布原始人工 DLC 项目；这里忠实使用公开 CSV 作为参考标签重新建工程。
"$CONDA_BIN" run --no-capture-output -n sbea \
  python scripts/prepare_official_dlc_project.py \
  --source-root "$POSE_ROOT" \
  --output-root "$PREPARED/dlc" \
  --project-name sbea_public_pose \
  --scorer sbea_public \
  --crop-size 320 \
  --training-fraction 0.8 \
  --likelihood-threshold 0.5 \
  --margin-fraction 0.25 \
  --create-training-dataset

printf 'prepare_finished=%s\n' "$(date --iso-8601=seconds)"
