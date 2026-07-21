#!/usr/bin/env bash
set -uo pipefail

# 先在50cm内部时间隔离valid上选超参数，再对独立20cm会话只评价一次。
# 即使内部质量门禁返回2，仍完成外部诊断评价，但最终状态保持非零，绝不伪装通过。
REPO_ROOT="${SBEA_CODE_ROOT:-/home/wk_workspace/code/SBeA}"
DATA_ROOT="${SBEA_DATA_ROOT:-/mnt/nas/rat_analyze/SBeA}"
PYTHON="${SBEA_PYTHON:-/home/miniconda3/envs/sbea/bin/python}"
UPSTREAM_STATUS="$DATA_ROOT/logs/reid_repair_ablation_20260719.status"
UPSTREAM_PID_FILE="$DATA_ROOT/logs/reid_repair_ablation_20260719.pid"
DISTILL_STATUS="$DATA_ROOT/logs/reid_distillation_repair_20260720.status"
DISTILL_PID_FILE="$DATA_ROOT/logs/reid_distillation_repair_20260720.pid"
EXTRA_STATUS="${SBEA_REID_EXTRA_STATUS:-}"
EXTRA_PID_FILE="${SBEA_REID_EXTRA_PID_FILE:-}"
EXTRA_VARIANT_NAME="${SBEA_REID_EXTRA_VARIANT_NAME:-}"
EXTRA_VARIANT_ROOT="${SBEA_REID_EXTRA_VARIANT_ROOT:-}"
ABLATION_ROOT="$DATA_ROOT/outputs/experiments/reid_repair_ablation_20260719"
ORIGINAL_ROOT="$DATA_ROOT/outputs/experiments/reid_imagenet_protocols_20260718"
OUTPUT_ROOT="${SBEA_REID_FINAL_OUTPUT_ROOT:-$DATA_ROOT/outputs/experiments/reid_repair_final_20260719}"
SELECTION_ROOT="$OUTPUT_ROOT/selection"
CROSS_ROOT="$OUTPUT_ROOT/cross_session_50cm_to_20cm"
CROSS_MANIFEST="${SBEA_REID_CROSS_MANIFEST:-$DATA_ROOT/outputs/official_full_from_initial_e2e_20260718/training/reid_manifest/manifest.csv}"
CROSS_SPLIT="${SBEA_REID_CROSS_SPLIT:-val}"
CROSS_DATASET_SUMMARY="${SBEA_REID_CROSS_DATASET_SUMMARY:-}"
AUTHOR="$DATA_ROOT/models/backbones/recovered_20260720/reid_author_50cm_teacher.recovered-20260720.pt"
AUTHOR_SHA="dbe2dd9ca01d27a695eb3d4e349bfd0101e4162137f2f4587fddc0fb9b429bb6"
STATUS="${SBEA_REID_FINAL_STATUS:-$DATA_ROOT/logs/reid_repair_finalize_20260719.status}"
LOG="${SBEA_REID_FINAL_LOG:-$DATA_ROOT/logs/reid_repair_finalize_20260719.log}"
PID_FILE="${SBEA_REID_FINAL_PID_FILE:-$DATA_ROOT/logs/reid_repair_finalize_20260719.pid}"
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

cd "$REPO_ROOT"
mkdir -p "$SELECTION_ROOT" "$CROSS_ROOT/candidate" "$CROSS_ROOT/author" \
  "$CROSS_ROOT/quality_gate" "$MONITOR_ROOT" "$(dirname "$STATUS")" \
  "$(dirname "$PID_FILE")"
printf '%s\n' "$$" > "$PID_FILE.tmp"
mv "$PID_FILE.tmp" "$PID_FILE"
rm -f "$STATUS"
printf 'reid_repair_finalize_wait_started=%s upstream=%s\n' \
  "$(date --iso-8601=seconds)" "$UPSTREAM_STATUS" >> "$LOG"
while [[ ! -s "$UPSTREAM_STATUS" ]]; do
  if [[ ! -s "$UPSTREAM_PID_FILE" ]]; then
    printf 'missing_reid_ablation_pid_file=%s\n' "$UPSTREAM_PID_FILE" >> "$LOG"
    exit 3
  fi
  upstream_pid="$(tr -d '[:space:]' < "$UPSTREAM_PID_FILE")"
  if [[ ! "$upstream_pid" =~ ^[0-9]+$ ]] || ! kill -0 "$upstream_pid" 2>/dev/null; then
    printf 'reid_ablation_disappeared_without_status pid=%s\n' "$upstream_pid" >> "$LOG"
    exit 3
  fi
  sleep 30
done
upstream_code="$(tr -d '[:space:]' < "$UPSTREAM_STATUS")"
printf 'reid_ablation_finished_observed=%s status=%s diagnostic_continues=true\n' \
  "$(date --iso-8601=seconds)" "$upstream_code" >> "$LOG"

# 蒸馏任务与本等待器同时观察普通消融状态。必须等蒸馏完成后再冻结最终候选，
# 否则会出现先选中低精度普通模型、随后才产生蒸馏模型的竞态。
printf 'reid_distillation_wait_started=%s upstream=%s\n' \
  "$(date --iso-8601=seconds)" "$DISTILL_STATUS" >> "$LOG"
while [[ ! -s "$DISTILL_STATUS" ]]; do
  if [[ ! -s "$DISTILL_PID_FILE" ]]; then
    printf 'missing_reid_distillation_pid_file=%s\n' "$DISTILL_PID_FILE" >> "$LOG"
    exit 3
  fi
  distill_pid="$(tr -d '[:space:]' < "$DISTILL_PID_FILE")"
  if [[ ! "$distill_pid" =~ ^[0-9]+$ ]] \
      || ! kill -0 "$distill_pid" 2>/dev/null; then
    printf 'reid_distillation_disappeared_without_status pid=%s\n' \
      "$distill_pid" >> "$LOG"
    exit 3
  fi
  sleep 30
done
distill_code="$(tr -d '[:space:]' < "$DISTILL_STATUS")"
printf 'reid_distillation_finished_observed=%s status=%s\n' \
  "$(date --iso-8601=seconds)" "$distill_code" >> "$LOG"
if [[ ! -s "$ABLATION_ROOT/teacher_distilled_margin1/evaluation/evaluation_summary.json" ]]; then
  printf 'missing_reid_distillation_evaluation status=%s path=%s\n' \
    "$distill_code" \
    "$ABLATION_ROOT/teacher_distilled_margin1/evaluation/evaluation_summary.json" \
    >> "$LOG"
  exit 3
fi

# 诊断产生的新候选通过环境变量接入；四个字段必须全有或全无，避免只等待
# 状态却漏加模型、或加入尚未完成的目录。旧finalizer不设置这些变量，行为不变。
extra_values=0
for value in "$EXTRA_STATUS" "$EXTRA_PID_FILE" \
  "$EXTRA_VARIANT_NAME" "$EXTRA_VARIANT_ROOT"; do
  if [[ -n "$value" ]]; then
    extra_values=$((extra_values + 1))
  fi
done
if [[ "$extra_values" != "0" && "$extra_values" != "4" ]]; then
  printf 'incomplete_reid_extra_variant_contract count=%s\n' "$extra_values" >> "$LOG"
  exit 3
fi
if [[ "$extra_values" == "4" ]]; then
  if [[ "$EXTRA_VARIANT_NAME" == *"="* || "$EXTRA_VARIANT_NAME" == *"/"* ]]; then
    printf 'invalid_reid_extra_variant_name=%s\n' "$EXTRA_VARIANT_NAME" >> "$LOG"
    exit 3
  fi
  printf 'reid_extra_variant_wait_started=%s status=%s\n' \
    "$(date --iso-8601=seconds)" "$EXTRA_STATUS" >> "$LOG"
  while [[ ! -s "$EXTRA_STATUS" ]]; do
    if [[ ! -s "$EXTRA_PID_FILE" ]]; then
      printf 'missing_reid_extra_variant_pid_file=%s\n' "$EXTRA_PID_FILE" >> "$LOG"
      exit 3
    fi
    extra_pid="$(tr -d '[:space:]' < "$EXTRA_PID_FILE")"
    if [[ ! "$extra_pid" =~ ^[0-9]+$ ]] \
        || ! kill -0 "$extra_pid" 2>/dev/null; then
      printf 'reid_extra_variant_disappeared_without_status pid=%s\n' \
        "$extra_pid" >> "$LOG"
      exit 3
    fi
    sleep 30
  done
  extra_code="$(tr -d '[:space:]' < "$EXTRA_STATUS")"
  printf 'reid_extra_variant_finished_observed=%s status=%s root=%s\n' \
    "$(date --iso-8601=seconds)" "$extra_code" "$EXTRA_VARIANT_ROOT" >> "$LOG"
  if [[ ! -s "$EXTRA_VARIANT_ROOT/evaluation/evaluation_summary.json" ]]; then
    printf 'missing_reid_extra_variant_evaluation status=%s path=%s\n' \
      "$extra_code" "$EXTRA_VARIANT_ROOT/evaluation/evaluation_summary.json" >> "$LOG"
    exit 3
  fi
fi

for required in "$CROSS_MANIFEST" "$AUTHOR" \
  "$ORIGINAL_ROOT/temporal_50cm/author_reference/evaluation_summary.json"; do
  if [[ ! -s "$required" ]]; then
    printf 'missing_reid_finalize_input=%s\n' "$required" >> "$LOG"
    exit 3
  fi
done
if [[ "$CROSS_SPLIT" != "val" && "$CROSS_SPLIT" != "test" ]]; then
  printf 'invalid_reid_cross_split=%s\n' "$CROSS_SPLIT" >> "$LOG"
  exit 3
fi
if [[ -n "$CROSS_DATASET_SUMMARY" ]]; then
  if [[ ! -s "$CROSS_DATASET_SUMMARY" ]]; then
    printf 'missing_reid_cross_dataset_summary=%s\n' \
      "$CROSS_DATASET_SUMMARY" >> "$LOG"
    exit 3
  fi
  "$PYTHON" - "$CROSS_DATASET_SUMMARY" "$CROSS_MANIFEST" "$CROSS_SPLIT" <<'PY' \
    >> "$LOG" 2>&1 || exit $?
import json, sys
from pathlib import Path
s = json.loads(Path(sys.argv[1]).read_text())
ok = (
    s.get("success") is True
    and s.get("manifest") == str(Path(sys.argv[2]).resolve())
    and s.get("split") == sys.argv[3]
    and s.get("used_for_training") is False
    and s.get("used_for_epoch_selection") is False
)
print(json.dumps({"external_dataset_contract_passed": ok, "summary": s}))
raise SystemExit(0 if ok else 3)
PY
fi
author_digest="$(sha256sum "$AUTHOR" | awk '{print $1}')"
if [[ "$author_digest" != "$AUTHOR_SHA" ]]; then
  printf 'reid_author_recovery_sha_mismatch path=%s actual=%s expected=%s\n' \
    "$AUTHOR" "$author_digest" "$AUTHOR_SHA" >> "$LOG"
  exit 3
fi

rm -f "$MONITOR_STOP" "$MONITOR_ROOT/resource_monitor.status"
"$PYTHON" scripts/monitor_resources.py \
  --output-csv "$MONITOR_ROOT/resource_samples.csv" \
  --project-root "$OUTPUT_ROOT" --stop-file "$MONITOR_STOP" \
  --completion-status "$MONITOR_ROOT/resource_monitor.status" \
  --interval-seconds 10 >> "$LOG" 2>&1 &
MONITOR_PID=$!

variants=(
  --variant "frozen_backbone=$ABLATION_ROOT/frozen_backbone"
  --variant "differential_lr_no_flip=$ABLATION_ROOT/differential_lr_no_flip"
  --variant "differential_lr_very_low=$ABLATION_ROOT/differential_lr_very_low"
)
for name in pseudolabel_margin20 pseudolabel_margin1 teacher_distilled_margin1; do
  if [[ -s "$ABLATION_ROOT/$name/evaluation/evaluation_summary.json" ]]; then
    variants+=(--variant "$name=$ABLATION_ROOT/$name")
  fi
done
if [[ "$extra_values" == "4" ]]; then
  variants+=(--variant "$EXTRA_VARIANT_NAME=$EXTRA_VARIANT_ROOT")
fi
"$PYTHON" scripts/select_reid_repair.py "${variants[@]}" \
  --author-summary "$ORIGINAL_ROOT/temporal_50cm/author_reference/evaluation_summary.json" \
  --author-training-audit "$DATA_ROOT/outputs/experiments/author_reid_training_audit_20260720/author_reid_training_audit.json" \
  --output-dir "$SELECTION_ROOT" --paper-temporal-macro-reference 0.83256 \
  --minimum-author-fraction 1.0 >> "$LOG" 2>&1
selection_code=$?
if [[ "$selection_code" != "0" && "$selection_code" != "2" ]]; then
  printf 'reid_repair_selection_failed=%s\n' "$selection_code" >> "$LOG"
  exit "$selection_code"
fi
printf 'reid_repair_selection_finished=%s status=%s\n' \
  "$(date --iso-8601=seconds)" "$selection_code" >> "$LOG"
selected="$(tr -d '\r\n' < "$SELECTION_ROOT/selected_checkpoint.txt")"
if [[ -z "$selected" || ! -s "$selected" ]]; then
  printf 'invalid_selected_reid_checkpoint=%s\n' "$selected" >> "$LOG"
  exit 3
fi

# 外部20cm会话在这里首次用于候选评价，且不再更新模型参数或选择epoch。
"$PYTHON" scripts/evaluate_reid_manifest.py \
  --checkpoint "$selected" --manifest "$CROSS_MANIFEST" \
  --output-root "$CROSS_ROOT/candidate" --device cuda:0 --batch-size 64 --workers 8 \
  --split "$CROSS_SPLIT" \
  --split-policy "valid-only selected on 50cm; one-shot external 20cm session" \
  >> "$CROSS_ROOT/candidate.log" 2>&1 || exit $?
"$PYTHON" scripts/evaluate_reid_manifest.py \
  --checkpoint "$AUTHOR" --manifest "$CROSS_MANIFEST" \
  --output-root "$CROSS_ROOT/author" --device cuda:0 --batch-size 64 --workers 8 \
  --split "$CROSS_SPLIT" \
  --split-policy "author control on the same one-shot external 20cm session" \
  >> "$CROSS_ROOT/author.log" 2>&1 || exit $?

"$PYTHON" scripts/audit_reid_repair_final.py \
  --selection-report "$SELECTION_ROOT/selection_report.json" \
  --candidate-summary "$CROSS_ROOT/candidate/evaluation_summary.json" \
  --author-summary "$CROSS_ROOT/author/evaluation_summary.json" \
  --expected-manifest "$CROSS_MANIFEST" --output-dir "$CROSS_ROOT/quality_gate" \
  --minimum-author-fraction 1.0 >> "$LOG" 2>&1
quality_code=$?
printf 'reid_repair_finalize_finished=%s status=%s selected=%s\n' \
  "$(date --iso-8601=seconds)" "$quality_code" "$selected" >> "$LOG"
exit "$quality_code"
