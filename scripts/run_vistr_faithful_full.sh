#!/usr/bin/env bash
set -uo pipefail

# 忠实SBeA VisTR训练：公开33,051采样位置、batch=1、30 epochs、官方384维COCO R101
# 初始化和发布学习率。外部valid逐epoch选模，test仅在valid达到作者epoch14后运行一次。
REPO_ROOT="${SBEA_CODE_ROOT:-/home/wk_workspace/code/SBeA}"
DATA_ROOT="${SBEA_DATA_ROOT:-/mnt/nas/rat_analyze/SBeA}"
PYTHON="${SBEA_PYTHON:-/home/miniconda3/envs/sbea/bin/python}"
UPSTREAM_STATUS="${SBEA_DLC_STATUS:-$DATA_ROOT/logs/dlc_camera_holdout_full_20260719.status}"
UPSTREAM_PID_FILE="${SBEA_DLC_PID_FILE:-$DATA_ROOT/logs/dlc_camera_holdout_full_20260719.pid}"
DATASET="$DATA_ROOT/data/official_full/extracted/SM_fig1_data/SBM-VIS-VIStR-12"
ARCHITECTURE_PRIMARY="$DATA_ROOT/models/official/fig2/vistr/checkpoint0014.pth"
ARCHITECTURE_RECOVERED="$DATA_ROOT/data/official_full/extracted/fig2_data/well-trained models/vistr/checkpoint0014.pth"
if [[ -n "${SBEA_VISTR_AUTHOR_CHECKPOINT:-}" ]]; then
  ARCHITECTURE="$SBEA_VISTR_AUTHOR_CHECKPOINT"
elif [[ -r "$ARCHITECTURE_PRIMARY" ]]; then
  ARCHITECTURE="$ARCHITECTURE_PRIMARY"
else
  ARCHITECTURE="$ARCHITECTURE_RECOVERED"
fi
COCO_PRIMARY="$DATA_ROOT/models/backbones/384_coco_r101.pth"
COCO_RECOVERED="$DATA_ROOT/models/backbones/recovered_20260720/384_coco_r101.pth"
if [[ -n "${SBEA_VISTR_COCO_PRETRAINED:-}" ]]; then
  COCO_PRETRAINED="$SBEA_VISTR_COCO_PRETRAINED"
elif [[ -r "$COCO_PRIMARY" ]]; then
  COCO_PRETRAINED="$COCO_PRIMARY"
else
  COCO_PRETRAINED="$COCO_RECOVERED"
fi
OUTPUT_ROOT="$DATA_ROOT/outputs/experiments/vistr_faithful_coco_r101_30e_20260719"
TRAIN_ROOT="$OUTPUT_ROOT/training"
SELECTION_ROOT="$OUTPUT_ROOT/checkpoint_selection"
STATUS="$DATA_ROOT/logs/vistr_faithful_full_20260719.status"
LOG="$DATA_ROOT/logs/vistr_faithful_full_20260719.log"
MONITOR_ROOT="$OUTPUT_ROOT/monitoring"
MONITOR_STOP="$MONITOR_ROOT/resource_monitor.stop"
MONITOR_PID=""

finish() {
  local shell_status=$?
  local final_status="$shell_status"
  if [[ -n "$MONITOR_PID" ]]; then
    touch "$MONITOR_STOP"
    wait "$MONITOR_PID"
    local monitor_code=$?
    MONITOR_PID=""
    if [[ "$monitor_code" != "0" && "$final_status" == "0" ]]; then
      final_status="$monitor_code"
    fi
    if [[ "$monitor_code" == "0" ]]; then
      "$PYTHON" scripts/summarize_resources.py \
        --input-csv "$MONITOR_ROOT/resource_samples.csv" \
        --output-dir "$MONITOR_ROOT" >> "$LOG" 2>&1
      local summary_code=$?
      if [[ "$summary_code" != "0" && "$final_status" == "0" ]]; then
        final_status="$summary_code"
      fi
    fi
  fi
  printf '%s\n' "$final_status" > "$STATUS.tmp"
  mv "$STATUS.tmp" "$STATUS"
}
trap finish EXIT

cd "$REPO_ROOT"
mkdir -p "$TRAIN_ROOT" "$SELECTION_ROOT" "$MONITOR_ROOT" "$(dirname "$STATUS")"
rm -f "$STATUS"
printf 'vistr_wait_started=%s upstream=%s\n' \
  "$(date --iso-8601=seconds)" "$UPSTREAM_STATUS" >> "$LOG"
while [[ ! -s "$UPSTREAM_STATUS" ]]; do
  if [[ ! -s "$UPSTREAM_PID_FILE" ]]; then
    printf 'missing_dlc_pid_file=%s\n' "$UPSTREAM_PID_FILE" >> "$LOG"
    exit 3
  fi
  upstream_pid="$(tr -d '[:space:]' < "$UPSTREAM_PID_FILE")"
  if [[ ! "$upstream_pid" =~ ^[0-9]+$ ]] || ! kill -0 "$upstream_pid" 2>/dev/null; then
    printf 'dlc_process_disappeared_without_status pid=%s\n' "$upstream_pid" >> "$LOG"
    exit 3
  fi
  sleep 30
done
upstream_code="$(tr -d '[:space:]' < "$UPSTREAM_STATUS")"
printf 'dlc_finished_observed=%s status=%s vistr_independent_continues=true\n' \
  "$(date --iso-8601=seconds)" "$upstream_code" >> "$LOG"

for required in "$DATASET/annotations/instances_train_sub.json" \
  "$ARCHITECTURE" "$COCO_PRETRAINED"; do
  if [[ ! -s "$required" || ! -r "$required" ]]; then
    printf 'missing_or_unreadable_vistr_input=%s\n' "$required" >> "$LOG"
    exit 3
  fi
done
coco_digest="$(sha256sum "$COCO_PRETRAINED" | awk '{print $1}')"
architecture_digest="$(sha256sum "$ARCHITECTURE" | awk '{print $1}')"
if [[ "$coco_digest" != "1091c790222f6e3687c30853aa8fda540c9693d3837fc52c2d9c09d57e48265c" ]]; then
  printf 'vistr_coco_sha256_mismatch=%s\n' "$coco_digest" >> "$LOG"
  exit 3
fi
if [[ "$architecture_digest" != "7eb2ef175f2093dd0c4268c998e7cebcd77df57d2cce0e32f141578f430325c7" ]]; then
  printf 'vistr_architecture_sha256_mismatch=%s\n' "$architecture_digest" >> "$LOG"
  exit 3
fi

rm -f "$MONITOR_STOP" "$MONITOR_ROOT/resource_monitor.status"
"$PYTHON" scripts/monitor_resources.py \
  --output-csv "$MONITOR_ROOT/resource_samples.csv" \
  --project-root "$OUTPUT_ROOT" --stop-file "$MONITOR_STOP" \
  --completion-status "$MONITOR_ROOT/resource_monitor.status" \
  --interval-seconds 10 >> "$LOG" 2>&1 &
MONITOR_PID=$!

training_complete=1
if [[ -s "$TRAIN_ROOT/training_summary.json" ]]; then
  "$PYTHON" - "$TRAIN_ROOT/training_summary.json" <<'PY'
import json
import sys
from pathlib import Path

summary = json.loads(Path(sys.argv[1]).read_text())
provenance = summary.get("training_provenance", {})
complete = (
    summary.get("success") is True
    and summary.get("epochs_requested") == 30
    and summary.get("dataset_samples") == 33051
    and provenance.get("root_initialization_mode")
    == "official_coco_pretrained_sbea_heads_reset"
    and provenance.get("coco_initialization", {}).get("exact_loaded_tensor_count") == 738
    and len(summary.get("history", [])) == 30
)
raise SystemExit(0 if complete else 1)
PY
  training_complete=$?
fi

if [[ "$training_complete" != "0" ]]; then
  mode=(
    --coco-pretrained-checkpoint "$COCO_PRETRAINED"
    --architecture-checkpoint "$ARCHITECTURE"
  )
  if [[ -s "$TRAIN_ROOT/checkpoint.pth" ]]; then
    mode=(--resume-checkpoint "$TRAIN_ROOT/checkpoint.pth")
    printf 'vistr_resume_checkpoint=%s\n' "$TRAIN_ROOT/checkpoint.pth" >> "$LOG"
  else
    printf 'vistr_root_initialization=official_coco_r101\n' >> "$LOG"
  fi
  /usr/bin/time -v "$PYTHON" scripts/train_vistr.py \
    --repo "$REPO_ROOT" --dataset-root "$DATASET" --output-dir "$TRAIN_ROOT" \
    --device cuda:0 --epochs 30 --batch-size 1 --workers 8 \
    --learning-rate 0.0001 --backbone-learning-rate 0.00001 \
    --random-seed 42 "${mode[@]}" >> "$TRAIN_ROOT/training.log" 2>&1
  train_code=$?
  if [[ "$train_code" != "0" ]]; then
    printf 'vistr_training_failed=%s\n' "$train_code" >> "$LOG"
    exit "$train_code"
  fi
else
  printf 'resume: validated completed faithful VisTR 30-epoch training\n' >> "$LOG"
fi

"$PYTHON" scripts/select_vistr_checkpoint.py \
  --repo "$REPO_ROOT" --checkpoint-dir "$TRAIN_ROOT" \
  --author-checkpoint "$ARCHITECTURE" --dataset-root "$DATASET" \
  --output-root "$SELECTION_ROOT" --device cuda:0 \
  --minimum-reference-fraction 1.0 \
  --maximum-area-median-relative-deviation 0.2 --run-test >> "$LOG" 2>&1
selection_code=$?
printf 'vistr_faithful_full_finished=%s status=%s\n' \
  "$(date --iso-8601=seconds)" "$selection_code" >> "$LOG"
exit "$selection_code"
