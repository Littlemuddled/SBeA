#!/usr/bin/env bash
set -uo pipefail

# 该任务只构建独立的弱监督消融数据，不占GPU，也不修改正式人工train/valid。
REPO_ROOT="${SBEA_CODE_ROOT:-/home/wk_workspace/code/SBeA}"
DATA_ROOT="${SBEA_DATA_ROOT:-/mnt/nas/rat_analyze/SBeA}"
PYTHON="${SBEA_PYTHON:-/home/miniconda3/envs/sbea/bin/python}"
PLAN="$REPO_ROOT/configs/official_reid_social_pseudolabel_20260720.json"
OUTPUT_ROOT="$DATA_ROOT/data/official_full/prepared/reid_social_pseudolabel_20260720_retry1"
LOG="$DATA_ROOT/logs/reid_social_pseudolabel_dataset_20260720_retry1.log"
STATUS="$DATA_ROOT/logs/reid_social_pseudolabel_dataset_20260720_retry1.status"
PID_FILE="$DATA_ROOT/logs/reid_social_pseudolabel_dataset_20260720_retry1.pid"

finish() {
  local code=$?
  printf '%s\n' "$code" > "$STATUS.tmp"
  mv "$STATUS.tmp" "$STATUS"
}
trap finish EXIT
trap 'exit 143' TERM
trap 'exit 130' INT

cd "$REPO_ROOT"
mkdir -p "$OUTPUT_ROOT" "$(dirname "$LOG")"
rm -f "$STATUS"
printf '%s\n' "$$" > "$PID_FILE"
printf 'reid_pseudolabel_dataset_started=%s label_source=author_prediction_not_gt\n' \
  "$(date --iso-8601=seconds)" >> "$LOG"
/usr/bin/time -v nice -n 10 "$PYTHON" scripts/build_reid_pseudolabel_dataset.py \
  --plan "$PLAN" --output-dir "$OUTPUT_ROOT" >> "$LOG" 2>&1
build_code=$?
if [[ "$build_code" != "0" ]]; then
  printf 'reid_pseudolabel_dataset_build_failed=%s\n' "$build_code" >> "$LOG"
  exit "$build_code"
fi

/usr/bin/time -v nice -n 10 "$PYTHON" scripts/validate_reid_pseudolabel_dataset.py \
  --dataset-root "$OUTPUT_ROOT" --minimum-pseudolabel-count 5000 \
  --forbidden-input-root "$DATA_ROOT/data/official_full/extracted/fig3_data/identification/oft_20cm_social" \
  >> "$LOG" 2>&1
independent_code=$?
if [[ "$independent_code" != "0" ]]; then
  printf 'reid_pseudolabel_independent_validation_failed=%s\n' \
    "$independent_code" >> "$LOG"
  exit "$independent_code"
fi

"$PYTHON" - "$OUTPUT_ROOT/dataset_summary.json" <<'PY' >> "$LOG" 2>&1
import json
import sys
from pathlib import Path

summary = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
manifest = summary.get("manifest", {})
valid = (
    summary.get("success") is True
    and summary.get("manual_ground_truth") is False
    and summary.get("label_source")
    == "author_corrpredid_model_prediction_pseudolabel_not_manual_ground_truth"
    and summary.get("session_count") == 5
    and len(summary.get("animal_ids", [])) == 10
    and summary.get("crop_count", 0) >= 5000
    and manifest.get("pseudolabel_train_count", 0) >= 5000
    and manifest.get("manual_validation_count") == 1800
    and manifest.get("external_20cm_used") is False
    and summary.get("sessions", [])[0].get("reference_validation", {}).get(
        "exact_mapping_accuracy", 0
    ) >= 0.999
)
if not valid:
    raise RuntimeError(f"ReID pseudolabel dataset quality contract failed: {summary}")
PY
validation_code=$?
printf 'reid_pseudolabel_dataset_finished=%s status=%s summary=%s\n' \
  "$(date --iso-8601=seconds)" "$validation_code" \
  "$OUTPUT_ROOT/dataset_summary.json" >> "$LOG"
exit "$validation_code"
