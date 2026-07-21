#!/usr/bin/env bash
set -uo pipefail

# logit-only蒸馏暴露出社会伪标签与教师冲突；本候选只使用教师一致伪标签，
# 并同时蒸馏1,792维池化特征。学生仍从ImageNet骨干和随机身份头开始。
REPO_ROOT="${SBEA_CODE_ROOT:-/home/wk_workspace/code/SBeA}"
DATA_ROOT="${SBEA_DATA_ROOT:-/mnt/nas/rat_analyze/SBeA}"
PYTHON="${SBEA_PYTHON:-/home/miniconda3/envs/sbea/bin/python}"
PRIOR_STATUS="$DATA_ROOT/logs/reid_distillation_repair_20260720.status"
PRIOR_PID_FILE="$DATA_ROOT/logs/reid_distillation_repair_20260720.pid"
PRIOR_FINAL_STATUS="$DATA_ROOT/logs/reid_repair_finalize_20260719.status"
PRIOR_FINAL_PID_FILE="$DATA_ROOT/logs/reid_repair_finalize_20260719.pid"
DATASET_ROOT="$DATA_ROOT/data/official_full/prepared/reid_teacher_consistent_margin1_20260720"
MANIFEST="$DATASET_ROOT/manifest.csv"
IMAGENET="$DATA_ROOT/models/backbones/recovered_20260720/efficientnet-b4-6ed6700e.recovered-20260720.pth"
TEACHER="$DATA_ROOT/models/backbones/recovered_20260720/reid_author_50cm_teacher.recovered-20260720.pt"
OUTPUT_ROOT="$DATA_ROOT/outputs/experiments/reid_feature_distillation_repair_20260720"
MONITOR_ROOT="$OUTPUT_ROOT/monitoring"
MONITOR_STOP="$MONITOR_ROOT/resource_monitor.stop"
LOG="$DATA_ROOT/logs/reid_feature_distillation_repair_20260720.log"
STATUS="$DATA_ROOT/logs/reid_feature_distillation_repair_20260720.status"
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

wait_for_task() {
  local name="$1"
  local status_file="$2"
  local pid_file="$3"
  printf '%s_wait_started=%s status=%s\n' \
    "$name" "$(date --iso-8601=seconds)" "$status_file" >> "$LOG"
  while [[ ! -s "$status_file" ]]; do
    if [[ ! -s "$pid_file" ]]; then
      printf '%s_missing_pid_file=%s\n' "$name" "$pid_file" >> "$LOG"
      return 3
    fi
    local pid
    pid="$(tr -d '[:space:]' < "$pid_file")"
    if [[ ! "$pid" =~ ^[0-9]+$ ]] || ! kill -0 "$pid" 2>/dev/null; then
      printf '%s_disappeared_without_status pid=%s\n' "$name" "$pid" >> "$LOG"
      return 3
    fi
    sleep 30
  done
  printf '%s_finished_observed=%s status=%s\n' \
    "$name" "$(date --iso-8601=seconds)" \
    "$(tr -d '[:space:]' < "$status_file")" >> "$LOG"
}

cd "$REPO_ROOT"
mkdir -p "$OUTPUT_ROOT" "$MONITOR_ROOT" "$(dirname "$STATUS")"
rm -f "$STATUS"
wait_for_task "logit_distillation" "$PRIOR_STATUS" "$PRIOR_PID_FILE" || exit $?
wait_for_task "prior_reid_finalize" "$PRIOR_FINAL_STATUS" \
  "$PRIOR_FINAL_PID_FILE" || exit $?

for item in \
  "$MANIFEST:b01a76620d259b15a36e5349256c2c4bfd7ed0dc019e3fa5d4a61d0729533e03" \
  "$IMAGENET:6ed6700e361e3878dc53f285f3df4abf9f39f6da23545cac065b7dc9467a8959" \
  "$TEACHER:dbe2dd9ca01d27a695eb3d4e349bfd0101e4162137f2f4587fddc0fb9b429bb6"; do
  path="${item%%:*}"
  expected="${item#*:}"
  if [[ ! -r "$path" ]]; then
    printf 'missing_or_unreadable_feature_distillation_input=%s\n' "$path" >> "$LOG"
    exit 3
  fi
  actual="$(sha256sum "$path" | awk '{print $1}')"
  if [[ "$actual" != "$expected" ]]; then
    printf 'feature_distillation_input_sha_mismatch path=%s actual=%s expected=%s\n' \
      "$path" "$actual" "$expected" >> "$LOG"
    exit 3
  fi
done

# 再读数据摘要，明确证明valid没有参与伪标签筛选，且2048个冲突样本确实被排除。
"$PYTHON" - "$DATASET_ROOT/dataset_summary.json" <<'PY' >> "$LOG" 2>&1 || exit $?
import json, sys
from pathlib import Path
s = json.loads(Path(sys.argv[1]).read_text())
ok = (
    s.get("success") is True
    and s.get("selection_scope") == "train_only_teacher_consistency_filter"
    and s.get("validation_used_for_filtering") is False
    and s.get("manual_train_count") == 7200
    and s.get("pseudolabel_retained_count") == 4798
    and s.get("pseudolabel_rejected_count") == 2048
    and s.get("validation_count") == 1800
)
print(json.dumps({"dataset_contract_passed": ok, "summary": s}))
raise SystemExit(0 if ok else 3)
PY

rm -f "$MONITOR_STOP" "$MONITOR_ROOT/resource_monitor.status"
"$PYTHON" scripts/monitor_resources.py \
  --output-csv "$MONITOR_ROOT/resource_samples.csv" \
  --project-root "$OUTPUT_ROOT" --stop-file "$MONITOR_STOP" \
  --completion-status "$MONITOR_ROOT/resource_monitor.status" \
  --interval-seconds 10 >> "$LOG" 2>&1 &
MONITOR_PID=$!

training_complete=1
if [[ -s "$OUTPUT_ROOT/training_summary.json" ]]; then
  "$PYTHON" - "$OUTPUT_ROOT/training_summary.json" "$MANIFEST" <<'PY'
import hashlib, json, sys
from pathlib import Path
s = json.loads(Path(sys.argv[1]).read_text())
m = Path(sys.argv[2]).resolve()
h = s.get("training_hyperparameters", {})
ok = (
    s.get("success") is True and s.get("epochs") == 60
    and s.get("manifest_fingerprint", {}).get("sha256")
    == hashlib.sha256(m.read_bytes()).hexdigest()
    and s.get("teacher_fingerprint", {}).get("sha256")
    == "dbe2dd9ca01d27a695eb3d4e349bfd0101e4162137f2f4587fddc0fb9b429bb6"
    and h.get("distillation_alpha") == 0.95
    and h.get("distillation_temperature") == 1.0
    and h.get("feature_distillation_weight") == 1.0
)
raise SystemExit(0 if ok else 1)
PY
  training_complete=$?
fi

if [[ "$training_complete" != "0" ]]; then
  mode=(--imagenet-checkpoint "$IMAGENET")
  if [[ -s "$OUTPUT_ROOT/last_training_checkpoint.pt" ]]; then
    mode=(--resume-checkpoint "$OUTPUT_ROOT/last_training_checkpoint.pt")
  fi
  /usr/bin/time -v "$PYTHON" scripts/train_reid.py \
    --manifest "$MANIFEST" --output-dir "$OUTPUT_ROOT" --device cuda:0 \
    --epochs 60 --batch-size 64 --workers 8 --prefetch-factor 4 \
    --checkpoint-every 5 --learning-rate 0.0005 \
    --backbone-learning-rate 0.00005 --weight-decay 0.0001 \
    --label-smoothing 0 --no-horizontal-flip --random-seed 20260720 \
    --amp --channels-last --allow-tf32 --cudnn-benchmark \
    --teacher-checkpoint "$TEACHER" --distillation-alpha 0.95 \
    --distillation-temperature 1.0 --feature-distillation-weight 1.0 \
    "${mode[@]}" >> "$LOG" 2>&1 || exit $?
else
  printf 'resume: validated completed ReID feature distillation training\n' >> "$LOG"
fi

"$PYTHON" scripts/evaluate_reid_manifest.py \
  --checkpoint "$OUTPUT_ROOT/best_model_state.pt" --manifest "$MANIFEST" \
  --output-root "$OUTPUT_ROOT/evaluation" --device cuda:0 \
  --batch-size 64 --workers 8 \
  --split-policy "feature distillation uses teacher-consistent train only; manual 50cm temporal valid selects" \
  >> "$LOG" 2>&1 || exit $?

"$PYTHON" - "$OUTPUT_ROOT/evaluation/evaluation_summary.json" \
  "$OUTPUT_ROOT/feature_distillation_quality_gate.json" >> "$LOG" <<'PY'
import json, os, sys
from pathlib import Path
summary_path = Path(sys.argv[1]).resolve()
summary = json.loads(summary_path.read_text())
measured = float(summary["macro_top1_accuracy"])
threshold = 0.8370337477797514
payload = {
    "success": True,
    "quality_passed": measured >= threshold,
    "selection_split": "manual_50cm_temporal_valid",
    "validation_used_for_pseudolabel_filtering": False,
    "external_20cm_used": False,
    "measured_macro_top1": measured,
    "paper_threshold": threshold,
    "evaluation_summary": str(summary_path),
}
output = Path(sys.argv[2])
temporary = output.with_suffix(".json.tmp")
temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
os.replace(temporary, output)
print(json.dumps(payload))
raise SystemExit(0 if payload["quality_passed"] else 2)
PY
quality_code=$?
printf 'reid_feature_distillation_finished=%s status=%s\n' \
  "$(date --iso-8601=seconds)" "$quality_code" >> "$LOG"
exit "$quality_code"
