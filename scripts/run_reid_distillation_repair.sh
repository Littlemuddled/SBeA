#!/usr/bin/env bash
set -uo pipefail

# 公开训练素材只有作者规模的10%；现有监督/伪标签候选不足时，用官方模型仅在train上蒸馏。
# 学生仍从ImageNet初始化，人工50cm valid和外部20cm都不参与梯度或epoch选择。
REPO_ROOT="${SBEA_CODE_ROOT:-/home/wk_workspace/code/SBeA}"
DATA_ROOT="${SBEA_DATA_ROOT:-/mnt/nas/rat_analyze/SBeA}"
PYTHON="${SBEA_PYTHON:-/home/miniconda3/envs/sbea/bin/python}"
UPSTREAM_STATUS="$DATA_ROOT/logs/reid_repair_ablation_20260719.status"
UPSTREAM_PID_FILE="$DATA_ROOT/logs/reid_repair_ablation_20260719.pid"
MANIFEST="$DATA_ROOT/data/official_full/prepared/reid_social_pseudolabel_margin1_assembled_20260720/manifest.csv"
IMAGENET="$DATA_ROOT/models/backbones/recovered_20260720/efficientnet-b4-6ed6700e.recovered-20260720.pth"
TEACHER="$DATA_ROOT/models/backbones/recovered_20260720/reid_author_50cm_teacher.recovered-20260720.pt"
OUTPUT_ROOT="$DATA_ROOT/outputs/experiments/reid_repair_ablation_20260719/teacher_distilled_margin1"
MONITOR_ROOT="$OUTPUT_ROOT/monitoring"
MONITOR_STOP="$MONITOR_ROOT/resource_monitor.stop"
LOG="$DATA_ROOT/logs/reid_distillation_repair_20260720.log"
STATUS="$DATA_ROOT/logs/reid_distillation_repair_20260720.status"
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
printf 'reid_distillation_wait_started=%s upstream=%s\n' \
  "$(date --iso-8601=seconds)" "$UPSTREAM_STATUS" >> "$LOG"
while [[ ! -s "$UPSTREAM_STATUS" ]]; do
  if [[ ! -s "$UPSTREAM_PID_FILE" ]]; then
    printf 'missing_reid_ablation_pid=%s\n' "$UPSTREAM_PID_FILE" >> "$LOG"
    exit 3
  fi
  upstream_pid="$(tr -d '[:space:]' < "$UPSTREAM_PID_FILE")"
  if [[ ! "$upstream_pid" =~ ^[0-9]+$ ]] || ! kill -0 "$upstream_pid" 2>/dev/null; then
    printf 'reid_ablation_disappeared_without_status pid=%s\n' "$upstream_pid" >> "$LOG"
    exit 3
  fi
  sleep 30
done
printf 'reid_distillation_upstream_finished=%s status=%s\n' \
  "$(date --iso-8601=seconds)" "$(tr -d '[:space:]' < "$UPSTREAM_STATUS")" >> "$LOG"

for item in \
  "$MANIFEST" \
  "$IMAGENET:6ed6700e361e3878dc53f285f3df4abf9f39f6da23545cac065b7dc9467a8959" \
  "$TEACHER:dbe2dd9ca01d27a695eb3d4e349bfd0101e4162137f2f4587fddc0fb9b429bb6"; do
  path="${item%%:*}"
  expected="${item#*:}"
  if [[ ! -r "$path" ]]; then
    printf 'missing_or_unreadable_distillation_input=%s\n' "$path" >> "$LOG"
    exit 3
  fi
  if [[ "$path" != "$MANIFEST" ]]; then
    actual="$(sha256sum "$path" | awk '{print $1}')"
    if [[ "$actual" != "$expected" ]]; then
      printf 'distillation_input_sha256_mismatch path=%s actual=%s\n' \
        "$path" "$actual" >> "$LOG"
      exit 3
    fi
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
if [[ -s "$OUTPUT_ROOT/training_summary.json" ]]; then
  "$PYTHON" - "$OUTPUT_ROOT/training_summary.json" "$MANIFEST" <<'PY'
import hashlib, json, sys
from pathlib import Path
s = json.loads(Path(sys.argv[1]).read_text())
m = Path(sys.argv[2]).resolve()
ok = (
    s.get("success") is True and s.get("epochs") == 60
    and s.get("manifest_fingerprint", {}).get("sha256")
    == hashlib.sha256(m.read_bytes()).hexdigest()
    and s.get("teacher_fingerprint", {}).get("sha256")
    == "dbe2dd9ca01d27a695eb3d4e349bfd0101e4162137f2f4587fddc0fb9b429bb6"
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
    --checkpoint-every 5 --learning-rate 0.0001 \
    --backbone-learning-rate 0.00001 --weight-decay 0.0001 \
    --label-smoothing 0.1 --no-horizontal-flip --random-seed 20260719 \
    --amp --channels-last --allow-tf32 --cudnn-benchmark \
    --teacher-checkpoint "$TEACHER" --distillation-alpha 0.7 \
    --distillation-temperature 2.0 "${mode[@]}" >> "$LOG" 2>&1 || exit $?
else
  printf 'resume: validated completed ReID distillation training\n' >> "$LOG"
fi

"$PYTHON" scripts/evaluate_reid_manifest.py \
  --checkpoint "$OUTPUT_ROOT/best_model_state.pt" --manifest "$MANIFEST" \
  --output-root "$OUTPUT_ROOT/evaluation" --device cuda:0 \
  --batch-size 64 --workers 8 \
  --split-policy "teacher distillation uses train only; manual 50cm temporal valid selects" \
  >> "$LOG" 2>&1 || exit $?

"$PYTHON" - "$OUTPUT_ROOT/evaluation/evaluation_summary.json" \
  "$OUTPUT_ROOT/distillation_quality_gate.json" >> "$LOG" <<'PY'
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
    "external_20cm_used": False,
    "teacher_used_on_validation": False,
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
printf 'reid_distillation_finished=%s status=%s\n' \
  "$(date --iso-8601=seconds)" "$quality_code" >> "$LOG"
exit "$quality_code"
