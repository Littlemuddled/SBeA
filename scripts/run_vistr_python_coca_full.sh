#!/usr/bin/env bash
set -uo pipefail

# 使用选中YOLACT现场生成的Linux Python COCA训练VisTR，单独保留数据血缘。
# 为避免争抢GPU，本任务等待当前修复版900帧E2E结束后才开始；上游质量失败不被吞掉，
# 但不会阻止这个独立诊断实验使用已经严格验收的COCA继续训练。
REPO_ROOT="${SBEA_CODE_ROOT:-/home/wk_workspace/code/SBeA}"
DATA_ROOT="${SBEA_DATA_ROOT:-/mnt/nas/rat_analyze/SBeA}"
PYTHON="${SBEA_PYTHON:-/home/miniconda3/envs/sbea/bin/python}"
COCA_ROOT="$DATA_ROOT/outputs/experiments/python_coca_selected70k_full_20260720_retry1"
COCA_STATUS="$DATA_ROOT/logs/python_coca_selected70k_full_20260720_retry1.status"
COCA_PID_FILE="$DATA_ROOT/logs/python_coca_selected70k_full_20260720_retry1.pid"
GPU_UPSTREAM_STATUS="$DATA_ROOT/logs/official_selected_repaired_full_e2e_20260720.status"
GPU_UPSTREAM_PID_FILE="$DATA_ROOT/logs/official_selected_repaired_full_e2e_20260720.pid"
AUTHOR_DATASET="$DATA_ROOT/data/official_full/extracted/SM_fig1_data/SBM-VIS-VIStR-12"
ARCHITECTURE="$DATA_ROOT/models/official/fig2/vistr/checkpoint0014.pth"
COCO_PRETRAINED="$DATA_ROOT/models/backbones/384_coco_r101.pth"
OUTPUT_ROOT="$DATA_ROOT/outputs/experiments/vistr_python_coca_selected70k_30e_20260720"
TRAIN_ROOT="$OUTPUT_ROOT/training"
SELECTION_ROOT="$OUTPUT_ROOT/checkpoint_selection"
EXTERNAL_ROOT="$OUTPUT_ROOT/external_official_test"
MONITOR_ROOT="$OUTPUT_ROOT/monitoring"
MONITOR_STOP="$MONITOR_ROOT/resource_monitor.stop"
MONITOR_PID=""
LOG="$DATA_ROOT/logs/vistr_python_coca_selected70k_30e_20260720.log"
STATUS="$DATA_ROOT/logs/vistr_python_coca_selected70k_30e_20260720.status"
PID_FILE="$DATA_ROOT/logs/vistr_python_coca_selected70k_30e_20260720.pid"

finish() {
  local shell_status=$?
  local final_status="$shell_status"
  set +e
  if [[ -n "$MONITOR_PID" ]]; then
    touch "$MONITOR_STOP"
    wait "$MONITOR_PID"
    local monitor_code=$?
    MONITOR_PID=""
    if [[ "$monitor_code" != "0" && "$final_status" == "0" ]]; then
      final_status="$monitor_code"
    fi
    if [[ "$monitor_code" == "0" && -s "$MONITOR_ROOT/resource_samples.csv" ]]; then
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
trap 'exit 143' TERM
trap 'exit 130' INT

wait_for_status() {
  local name="$1"
  local status_path="$2"
  local pid_path="$3"
  while [[ ! -s "$status_path" ]]; do
    if [[ ! -s "$pid_path" ]]; then
      printf 'missing_upstream_pid name=%s path=%s\n' "$name" "$pid_path" >> "$LOG"
      return 3
    fi
    local upstream_pid
    upstream_pid="$(tr -d '[:space:]' < "$pid_path")"
    if [[ ! "$upstream_pid" =~ ^[0-9]+$ ]] || ! kill -0 "$upstream_pid" 2>/dev/null; then
      printf 'upstream_disappeared_without_status name=%s pid=%s\n' \
        "$name" "$upstream_pid" >> "$LOG"
      return 3
    fi
    sleep 30
  done
  printf 'upstream_observed name=%s status=%s time=%s\n' \
    "$name" "$(tr -d '[:space:]' < "$status_path")" \
    "$(date --iso-8601=seconds)" >> "$LOG"
}

cd "$REPO_ROOT"
mkdir -p "$TRAIN_ROOT" "$SELECTION_ROOT" "$EXTERNAL_ROOT" "$MONITOR_ROOT" \
  "$(dirname "$STATUS")"
rm -f "$STATUS"
printf '%s\n' "$$" > "$PID_FILE"
printf 'python_coca_vistr_wait_started=%s\n' "$(date --iso-8601=seconds)" >> "$LOG"

wait_for_status "python_coca" "$COCA_STATUS" "$COCA_PID_FILE" || exit $?
if [[ "$(tr -d '[:space:]' < "$COCA_STATUS")" != "0" ]]; then
  printf 'python_coca_failed status=%s\n' "$(cat "$COCA_STATUS")" >> "$LOG"
  exit 2
fi
wait_for_status "current_repaired_e2e" \
  "$GPU_UPSTREAM_STATUS" "$GPU_UPSTREAM_PID_FILE" || exit $?

# 训练前重新执行独立COCA验收，防止等待期间数据被改动。
"$PYTHON" scripts/validate_public_coca_full.py \
  --dataset-root "$COCA_ROOT" --author-dataset-root "$AUTHOR_DATASET" \
  >> "$LOG" 2>&1 || exit $?

for required in \
  "$COCA_ROOT/validation_summary.json" \
  "$COCA_ROOT/annotations/instances_train_sub.json" \
  "$COCA_ROOT/annotations/instances_valid_sub.json" \
  "$COCA_ROOT/annotations/instances_test_sub.json" \
  "$ARCHITECTURE" "$COCO_PRETRAINED"; do
  if [[ ! -s "$required" ]]; then
    printf 'missing_python_coca_vistr_input=%s\n' "$required" >> "$LOG"
    exit 3
  fi
done

rm -f "$MONITOR_STOP" "$MONITOR_ROOT/resource_monitor.status"
"$PYTHON" scripts/monitor_resources.py \
  --output-csv "$MONITOR_ROOT/resource_samples.csv" \
  --project-root "$OUTPUT_ROOT" --stop-file "$MONITOR_STOP" \
  --completion-status "$MONITOR_ROOT/resource_monitor.status" \
  --interval-seconds 10 >> "$LOG" 2>&1 &
MONITOR_PID=$!

training_complete=1
if [[ -s "$TRAIN_ROOT/training_summary.json" ]]; then
  "$PYTHON" - "$TRAIN_ROOT/training_summary.json" "$COCA_ROOT" <<'PY'
import json
import sys
from pathlib import Path

summary = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
provenance = summary.get("training_provenance", {})
complete = (
    summary.get("success") is True
    and Path(summary.get("dataset_root", "")).resolve() == Path(sys.argv[2]).resolve()
    and summary.get("epochs_requested") == 30
    and summary.get("dataset_samples") == 33051
    and len(summary.get("history", [])) == 30
    and provenance.get("root_initialization_mode")
    == "official_coco_pretrained_sbea_heads_reset"
    and provenance.get("coco_initialization", {}).get("exact_loaded_tensor_count") == 738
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
    printf 'python_coca_vistr_resume=%s\n' "$TRAIN_ROOT/checkpoint.pth" >> "$LOG"
  fi
  /usr/bin/time -v "$PYTHON" scripts/train_vistr.py \
    --repo "$REPO_ROOT" --dataset-root "$COCA_ROOT" --output-dir "$TRAIN_ROOT" \
    --device cuda:0 --epochs 30 --batch-size 1 --workers 8 \
    --learning-rate 0.0001 --backbone-learning-rate 0.00001 \
    --random-seed 42 "${mode[@]}" >> "$TRAIN_ROOT/training.log" 2>&1
  train_code=$?
  if [[ "$train_code" != "0" ]]; then
    printf 'python_coca_vistr_training_failed=%s\n' "$train_code" >> "$LOG"
    exit "$train_code"
  fi
fi

# 只在新COCA valid上选择epoch；这里不读取任何test结果。
"$PYTHON" scripts/select_vistr_checkpoint.py \
  --repo "$REPO_ROOT" --checkpoint-dir "$TRAIN_ROOT" \
  --author-checkpoint "$ARCHITECTURE" --dataset-root "$COCA_ROOT" \
  --output-root "$SELECTION_ROOT" --device cuda:0 \
  --minimum-reference-fraction 1.0 \
  --maximum-area-median-relative-deviation 0.2 >> "$LOG" 2>&1
selection_code=$?
if [[ "$selection_code" != "0" ]]; then
  printf 'python_coca_vistr_valid_gate_failed=%s\n' "$selection_code" >> "$LOG"
  exit "$selection_code"
fi

# valid选模完成后，作者公开test只评价一次，并与作者checkpoint走同一协议。
"$PYTHON" scripts/evaluate_vistr_dataset.py \
  --repo "$REPO_ROOT" --checkpoint "$SELECTION_ROOT/selected_checkpoint.pth" \
  --dataset-root "$AUTHOR_DATASET" --split test \
  --output-root "$EXTERNAL_ROOT/candidate" --device cuda:0 \
  >> "$EXTERNAL_ROOT/candidate.log" 2>&1 || exit $?
"$PYTHON" scripts/evaluate_vistr_dataset.py \
  --repo "$REPO_ROOT" --checkpoint "$ARCHITECTURE" \
  --dataset-root "$AUTHOR_DATASET" --split test \
  --output-root "$EXTERNAL_ROOT/author" --device cuda:0 \
  >> "$EXTERNAL_ROOT/author.log" 2>&1 || exit $?
"$PYTHON" scripts/compare_vistr_external_test.py \
  --candidate-summary "$EXTERNAL_ROOT/candidate/evaluation_summary.json" \
  --author-summary "$EXTERNAL_ROOT/author/evaluation_summary.json" \
  --selection-report "$SELECTION_ROOT/selection_report.json" \
  --output-root "$EXTERNAL_ROOT/quality_gate" \
  --minimum-reference-fraction 1.0 \
  --maximum-area-median-relative-deviation 0.2 >> "$LOG" 2>&1
quality_code=$?
printf 'python_coca_vistr_finished=%s status=%s\n' \
  "$(date --iso-8601=seconds)" "$quality_code" >> "$LOG"
exit "$quality_code"
