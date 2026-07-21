#!/usr/bin/env bash
set -eo pipefail

source /home/miniconda3/etc/profile.d/conda.sh
conda activate sbea
cd /home/wk_workspace/code/SBeA

DATA_ROOT=/mnt/nas/rat_analyze/SBeA
SOURCE_ROOT="$DATA_ROOT/outputs/experiments/yolact_selected70k_public_coca_sources_mined_20260720"
SOURCE_STATUS="$DATA_ROOT/logs/yolact_selected70k_public_coca_sources_mined_20260720.status"
SOURCE_PID_FILE="$DATA_ROOT/logs/yolact_selected70k_public_coca_sources_mined_20260720.pid"
MANIFEST="$SOURCE_ROOT/coca_source_manifest.json"
AUTHOR_ROOT="$DATA_ROOT/data/official_full/extracted/SM_fig1_data/SBM-VIS-VIStR-12"
RUN_TAG="${SBEA_PUBLIC_COCA_RUN_TAG:-20260720}"
OUTPUT_ROOT="${SBEA_PUBLIC_COCA_OUTPUT_ROOT:-$DATA_ROOT/outputs/experiments/python_coca_selected70k_full_$RUN_TAG}"
LOG="$DATA_ROOT/logs/python_coca_selected70k_full_$RUN_TAG.log"
STATUS="$DATA_ROOT/logs/python_coca_selected70k_full_$RUN_TAG.status"
PID_FILE="$DATA_ROOT/logs/python_coca_selected70k_full_$RUN_TAG.pid"
VALIDATION_LOG="$DATA_ROOT/logs/python_coca_selected70k_full_validation_$RUN_TAG.log"
BACKGROUND_SAMPLE_COUNT="${SBEA_COCA_BACKGROUND_SAMPLE_COUNT:-120}"
MINIMUM_VISIBLE_FRACTION="${SBEA_COCA_MINIMUM_VISIBLE_FRACTION:-0.10}"

echo $$ > "$PID_FILE"
rm -f "$STATUS"
trap 'code=$?; if [[ ! -f "$STATUS" ]]; then echo "$code" > "$STATUS"; fi' EXIT
while [[ ! -f "$SOURCE_STATUS" ]]; do
  source_pid=$(cat "$SOURCE_PID_FILE" 2>/dev/null || true)
  if [[ -z "$source_pid" ]] || ! kill -0 "$source_pid" 2>/dev/null; then
    echo "YOLACT COCA source task ended without status" >&2
    exit 75
  fi
  sleep 30
done
if [[ "$(cat "$SOURCE_STATUS")" != "0" ]]; then
  echo "YOLACT COCA source task failed with status $(cat "$SOURCE_STATUS")" >&2
  exit 2
fi

if [[ -f "$OUTPUT_ROOT/coca_summary.json" ]]; then
  python scripts/validate_public_coca_full.py \
    --dataset-root "$OUTPUT_ROOT" \
    --author-dataset-root "$AUTHOR_ROOT" >"$VALIDATION_LOG" 2>&1
  echo 0 > "$STATUS"
  exit 0
fi
if [[ -d "$OUTPUT_ROOT" ]] && [[ -n "$(find "$OUTPUT_ROOT" -mindepth 1 -print -quit)" ]]; then
  echo "Refusing to mix with incomplete COCA output: $OUTPUT_ROOT" >&2
  exit 1
fi
mkdir -p "$OUTPUT_ROOT"

set +e
/usr/bin/time -v python scripts/generate_coca_vis_dataset.py \
  --source-manifest "$MANIFEST" \
  --output-dir "$OUTPUT_ROOT" \
  --category-name mouse \
  --random-seed 42 \
  --maximum-trajectory-attempts 16 \
  --background-sample-count "$BACKGROUND_SAMPLE_COUNT" \
  --minimum-visible-mask-fraction "$MINIMUM_VISIBLE_FRACTION" >"$LOG" 2>&1
code=$?
set -e
if [[ "$code" -eq 0 ]]; then
  set +e
  /usr/bin/time -v python scripts/validate_public_coca_full.py \
    --dataset-root "$OUTPUT_ROOT" \
    --author-dataset-root "$AUTHOR_ROOT" >"$VALIDATION_LOG" 2>&1
  code=$?
  set -e
fi
echo "$code" > "$STATUS"
exit "$code"
