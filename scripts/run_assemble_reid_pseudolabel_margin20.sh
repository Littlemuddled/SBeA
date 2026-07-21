#!/usr/bin/env bash
set -uo pipefail

REPO_ROOT="${SBEA_CODE_ROOT:-/home/wk_workspace/code/SBeA}"
DATA_ROOT="${SBEA_DATA_ROOT:-/mnt/nas/rat_analyze/SBeA}"
PYTHON="${SBEA_PYTHON:-/home/miniconda3/envs/sbea/bin/python}"
UPSTREAM_STATUS="$DATA_ROOT/logs/reid_50cm_rebuilt_20260720.status"
UPSTREAM_PID_FILE="$DATA_ROOT/logs/reid_50cm_rebuilt_20260720.pid"
PSEUDO_ROOT="$DATA_ROOT/data/official_full/prepared/reid_social_pseudolabel_20260720_retry1"
BASE_MANIFEST="$DATA_ROOT/data/official_full/prepared/reid_protocols/50cm_temporal_80_20_rebuilt_20260720/manifest.csv"
OUTPUT_ROOT="$DATA_ROOT/data/official_full/prepared/reid_social_pseudolabel_margin20_assembled_20260720"
LOG="$DATA_ROOT/logs/reid_social_pseudolabel_margin20_assembled_20260720.log"
STATUS="$DATA_ROOT/logs/reid_social_pseudolabel_margin20_assembled_20260720.status"
PID_FILE="$DATA_ROOT/logs/reid_social_pseudolabel_margin20_assembled_20260720.pid"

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
printf 'reid_margin20_assembly_wait_started=%s upstream=%s\n' \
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
"$PYTHON" scripts/assemble_reid_pseudolabel_manifest.py \
  --pseudolabel-root "$PSEUDO_ROOT" --base-manifest "$BASE_MANIFEST" \
  --mapping-reference-npz "$DATA_ROOT/outputs/regression/unified_rec11_30s_external_full_python_visual_v1/stages/reconstruction/rec11-A1A2-20220803-full-python-visual-v1-30s-reconstruction.npz" \
  --output-dir "$OUTPUT_ROOT" >> "$LOG" 2>&1 || exit $?
/usr/bin/time -v nice -n 10 "$PYTHON" scripts/validate_reid_pseudolabel_dataset.py \
  --dataset-root "$OUTPUT_ROOT" --minimum-pseudolabel-count 5000 \
  --forbidden-input-root "$DATA_ROOT/data/official_full/extracted/fig3_data/identification/oft_20cm_social" \
  >> "$LOG" 2>&1
code=$?
printf 'reid_margin20_assembly_finished=%s status=%s manifest=%s\n' \
  "$(date --iso-8601=seconds)" "$code" "$OUTPUT_ROOT/manifest.csv" >> "$LOG"
exit "$code"
