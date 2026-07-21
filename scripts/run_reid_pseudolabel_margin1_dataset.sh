#!/usr/bin/env bash
set -uo pipefail

# 高召回伪标签候选：唯一消融变量是几何margin从20降到1；rec11参考区间仍要求>=99.9%。
REPO_ROOT="${SBEA_CODE_ROOT:-/home/wk_workspace/code/SBeA}"
DATA_ROOT="${SBEA_DATA_ROOT:-/mnt/nas/rat_analyze/SBeA}"
PYTHON="${SBEA_PYTHON:-/home/miniconda3/envs/sbea/bin/python}"
UPSTREAM_STATUS="$DATA_ROOT/logs/reid_50cm_rebuilt_20260720.status"
UPSTREAM_PID_FILE="$DATA_ROOT/logs/reid_50cm_rebuilt_20260720.pid"
PLAN="$REPO_ROOT/configs/official_reid_social_pseudolabel_20260720.json"
BASE_MANIFEST="$DATA_ROOT/data/official_full/prepared/reid_protocols/50cm_temporal_80_20_rebuilt_20260720/manifest.csv"
OUTPUT_ROOT="$DATA_ROOT/data/official_full/prepared/reid_social_pseudolabel_margin1_20260720"
LOG="$DATA_ROOT/logs/reid_social_pseudolabel_margin1_20260720.log"
STATUS="$DATA_ROOT/logs/reid_social_pseudolabel_margin1_20260720.status"
PID_FILE="$DATA_ROOT/logs/reid_social_pseudolabel_margin1_20260720.pid"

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
printf 'reid_margin1_wait_started=%s upstream=%s only_ablation=minimum_mapping_margin\n' \
  "$(date --iso-8601=seconds)" "$UPSTREAM_STATUS" >> "$LOG"
while [[ ! -s "$UPSTREAM_STATUS" ]]; do
  if [[ ! -s "$UPSTREAM_PID_FILE" ]]; then
    exit 3
  fi
  upstream_pid="$(tr -d '[:space:]' < "$UPSTREAM_PID_FILE")"
  if [[ ! "$upstream_pid" =~ ^[0-9]+$ ]] || ! kill -0 "$upstream_pid" 2>/dev/null; then
    exit 3
  fi
  sleep 30
done
if [[ "$(tr -d '[:space:]' < "$UPSTREAM_STATUS")" != "0" ]]; then
  printf 'reid_50cm_rebuild_not_accepted=%s\n' "$(cat "$UPSTREAM_STATUS")" >> "$LOG"
  exit 2
fi
/usr/bin/time -v nice -n 10 "$PYTHON" scripts/build_reid_pseudolabel_dataset.py \
  --plan "$PLAN" --base-manifest "$BASE_MANIFEST" \
  --minimum-mapping-margin-px 1.0 --output-dir "$OUTPUT_ROOT" >> "$LOG" 2>&1
build_code=$?
if [[ "$build_code" != "0" ]]; then
  printf 'reid_margin1_build_failed=%s\n' "$build_code" >> "$LOG"
  exit "$build_code"
fi
/usr/bin/time -v nice -n 10 "$PYTHON" scripts/validate_reid_pseudolabel_dataset.py \
  --dataset-root "$OUTPUT_ROOT" --minimum-pseudolabel-count 6000 \
  --forbidden-input-root "$DATA_ROOT/data/official_full/extracted/fig3_data/identification/oft_20cm_social" \
  >> "$LOG" 2>&1
code=$?
printf 'reid_margin1_finished=%s status=%s manifest=%s\n' \
  "$(date --iso-8601=seconds)" "$code" "$OUTPUT_ROOT/manifest.csv" >> "$LOG"
exit "$code"
