#!/usr/bin/env bash
set -uo pipefail

# YOLACT/四组消融释放GPU后，依次训练三套EfficientNet-B4协议。所有任务使用同一个经
# SHA-256验证的ImageNet骨干，身份头随机初始化；每套都评价候选和作者checkpoint。
REPO_ROOT="${SBEA_CODE_ROOT:-/home/wk_workspace/code/SBeA}"
DATA_ROOT="${SBEA_DATA_ROOT:-/mnt/nas/rat_analyze/SBeA}"
PYTHON="${SBEA_PYTHON:-/home/miniconda3/envs/sbea/bin/python}"
UPSTREAM_STATUS="${SBEA_ABLATION_STATUS:-$DATA_ROOT/logs/rec11_vistr_dlc_2x2_20260718.status}"
UPSTREAM_PID_FILE="${SBEA_ABLATION_PID_FILE:-$DATA_ROOT/logs/rec11_vistr_dlc_2x2_20260718.pid}"
OUTPUT_ROOT="${SBEA_REID_PROTOCOL_ROOT:-$DATA_ROOT/outputs/experiments/reid_imagenet_protocols_20260718}"
IMAGENET="$DATA_ROOT/models/backbones/efficientnet-b4-6ed6700e.pth"
AUTHOR="$DATA_ROOT/models/official/fig3/id_50cm/reidmodel-body-test20220803-multi-True-effnet.pt"
STATUS="$DATA_ROOT/logs/reid_imagenet_protocols_20260718.status"
LOG="$DATA_ROOT/logs/reid_imagenet_protocols_20260718.log"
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
mkdir -p "$OUTPUT_ROOT" "$MONITOR_ROOT" "$(dirname "$STATUS")"
rm -f "$STATUS"
printf 'reid_protocol_wait_started=%s upstream=%s\n' \
  "$(date --iso-8601=seconds)" "$UPSTREAM_STATUS" >> "$LOG"
while [[ ! -s "$UPSTREAM_STATUS" ]]; do
  if [[ ! -s "$UPSTREAM_PID_FILE" ]]; then
    printf 'missing_ablation_pid_file=%s\n' "$UPSTREAM_PID_FILE" >> "$LOG"
    exit 3
  fi
  upstream_pid="$(tr -d '[:space:]' < "$UPSTREAM_PID_FILE")"
  if [[ ! "$upstream_pid" =~ ^[0-9]+$ ]] || ! kill -0 "$upstream_pid" 2>/dev/null; then
    printf 'ablation_process_disappeared_without_status pid=%s\n' \
      "$upstream_pid" >> "$LOG"
    exit 3
  fi
  sleep 30
done
upstream_code="$(tr -d '[:space:]' < "$UPSTREAM_STATUS")"
printf 'ablation_finished_observed=%s status=%s reid_independent_continues=true\n' \
  "$(date --iso-8601=seconds)" "$upstream_code" >> "$LOG"

for required in "$IMAGENET" "$AUTHOR"; do
  if [[ ! -s "$required" ]]; then
    printf 'missing_reid_weight=%s\n' "$required" >> "$LOG"
    exit 3
  fi
done
digest="$(sha256sum "$IMAGENET" | awk '{print $1}')"
if [[ "$digest" != "6ed6700e361e3878dc53f285f3df4abf9f39f6da23545cac065b7dc9467a8959" ]]; then
  printf 'imagenet_sha256_mismatch=%s\n' "$digest" >> "$LOG"
  exit 3
fi

rm -f "$MONITOR_STOP" "$MONITOR_ROOT/resource_monitor.status"
"$PYTHON" scripts/monitor_resources.py \
  --output-csv "$MONITOR_ROOT/resource_samples.csv" \
  --project-root "$OUTPUT_ROOT" \
  --stop-file "$MONITOR_STOP" \
  --completion-status "$MONITOR_ROOT/resource_monitor.status" \
  --interval-seconds 10 >> "$LOG" 2>&1 &
MONITOR_PID=$!

run_protocol() {
  local name="$1"
  local manifest="$2"
  local policy="$3"
  local root="$OUTPUT_ROOT/$name"
  local protocol_status="$DATA_ROOT/logs/reid_${name}_20260718.status"
  mkdir -p "$root/evaluation" "$root/author_reference"
  rm -f "$protocol_status"
  local training_complete=1
  if [[ -s "$root/training_summary.json" ]]; then
    "$PYTHON" - "$root/training_summary.json" <<'PY'
import json, sys
from pathlib import Path
s=json.loads(Path(sys.argv[1]).read_text())
raise SystemExit(0 if s.get('success') is True and s.get('epochs') == 30 and s.get('root_initialization_mode') == 'imagenet_backbone_random_identity_head' else 1)
PY
    training_complete=$?
  fi
  if [[ "$training_complete" != "0" ]]; then
    local mode=(--imagenet-checkpoint "$IMAGENET")
    if [[ -s "$root/last_training_checkpoint.pt" ]]; then
      mode=(--resume-checkpoint "$root/last_training_checkpoint.pt")
    fi
    /usr/bin/time -v "$PYTHON" scripts/train_reid.py \
      --manifest "$manifest" --output-dir "$root" --device cuda:0 \
      --epochs 30 --batch-size 64 --workers 8 --learning-rate 0.0001 \
      --weight-decay 0.00001 --random-seed 20260718 \
      "${mode[@]}" >> "$root/training.log" 2>&1
    local train_code=$?
    if [[ "$train_code" != "0" ]]; then
      printf '%s\n' "$train_code" > "$protocol_status"
      return "$train_code"
    fi
  else
    printf 'resume: validated completed ReID protocol=%s\n' "$name" >> "$LOG"
  fi
  "$PYTHON" scripts/evaluate_reid_manifest.py \
    --checkpoint "$root/best_model_state.pt" --manifest "$manifest" \
    --output-root "$root/evaluation" --device cuda:0 --batch-size 64 --workers 8 \
    --split-policy "$policy" >> "$root/evaluation.log" 2>&1
  local eval_code=$?
  if [[ "$eval_code" != "0" ]]; then
    printf '%s\n' "$eval_code" > "$protocol_status"
    return "$eval_code"
  fi
  "$PYTHON" scripts/evaluate_reid_manifest.py \
    --checkpoint "$AUTHOR" --manifest "$manifest" \
    --output-root "$root/author_reference" --device cuda:0 --batch-size 64 --workers 8 \
    --split-policy "$policy" >> "$root/author_reference.log" 2>&1
  local author_code=$?
  printf '%s\n' "$author_code" > "$protocol_status"
  return "$author_code"
}

run_protocol \
  "temporal_50cm" \
  "$DATA_ROOT/data/official_full/prepared/reid_protocols/50cm_temporal_80_20/manifest.csv" \
  "50cm published 30s session: first 24s train, final 6s validation; paper ratio only" || exit $?
run_protocol \
  "temporal_20cm" \
  "$DATA_ROOT/data/official_full/prepared/reid_protocols/20cm_temporal_80_20/manifest.csv" \
  "20cm published 30s session: first 24s train, final 6s validation; paper ratio only" || exit $?
run_protocol \
  "cross_session_50cm_to_20cm" \
  "$DATA_ROOT/outputs/official_full_from_initial_e2e_20260718/training/reid_manifest/manifest.csv" \
  "50cm published session trains; distinct 20cm published session validates" || exit $?

"$PYTHON" scripts/aggregate_reid_protocols.py \
  --experiment "temporal_50cm=$OUTPUT_ROOT/temporal_50cm" \
  --experiment "temporal_20cm=$OUTPUT_ROOT/temporal_20cm" \
  --experiment "cross_session_50cm_to_20cm=$OUTPUT_ROOT/cross_session_50cm_to_20cm" \
  --output-dir "$OUTPUT_ROOT/aggregate" >> "$LOG" 2>&1 || exit $?

"$PYTHON" scripts/audit_reid_protocol_quality.py \
  --aggregate-report "$OUTPUT_ROOT/aggregate/reid_protocol_report.json" \
  --author-reference "temporal_50cm=$OUTPUT_ROOT/temporal_50cm/author_reference/evaluation_summary.json" \
  --author-reference "temporal_20cm=$OUTPUT_ROOT/temporal_20cm/author_reference/evaluation_summary.json" \
  --author-reference "cross_session_50cm_to_20cm=$OUTPUT_ROOT/cross_session_50cm_to_20cm/author_reference/evaluation_summary.json" \
  --output-dir "$OUTPUT_ROOT/quality_gate" >> "$LOG" 2>&1
quality_code=$?
printf 'reid_protocols_finished=%s status=%s\n' \
  "$(date --iso-8601=seconds)" "$quality_code" >> "$LOG"
exit "$quality_code"
