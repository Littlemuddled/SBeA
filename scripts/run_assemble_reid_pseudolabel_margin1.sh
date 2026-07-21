#!/usr/bin/env bash
set -uo pipefail

REPO_ROOT="${SBEA_CODE_ROOT:-/home/wk_workspace/code/SBeA}"
DATA_ROOT="${SBEA_DATA_ROOT:-/mnt/nas/rat_analyze/SBeA}"
PYTHON="${SBEA_PYTHON:-/home/miniconda3/envs/sbea/bin/python}"
UPSTREAM_STATUS="$DATA_ROOT/logs/reid_social_pseudolabel_margin1_20260720.status"
UPSTREAM_PID_FILE="$DATA_ROOT/logs/reid_social_pseudolabel_margin1_20260720.pid"
PSEUDO_ROOT="$DATA_ROOT/data/official_full/prepared/reid_social_pseudolabel_margin1_20260720"
BASE_MANIFEST="$DATA_ROOT/data/official_full/prepared/reid_protocols/50cm_temporal_80_20_rebuilt_20260720/manifest.csv"
OUTPUT_ROOT="$DATA_ROOT/data/official_full/prepared/reid_social_pseudolabel_margin1_assembled_20260720"
REFERENCE="$DATA_ROOT/outputs/regression/unified_rec11_30s_external_full_python_visual_v1/stages/reconstruction/rec11-A1A2-20220803-full-python-visual-v1-30s-reconstruction.npz"
LOG="$DATA_ROOT/logs/reid_social_pseudolabel_margin1_assembled_20260720.log"
STATUS="$DATA_ROOT/logs/reid_social_pseudolabel_margin1_assembled_20260720.status"
PID_FILE="$DATA_ROOT/logs/reid_social_pseudolabel_margin1_assembled_20260720.pid"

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
printf 'reid_margin1_assembly_wait_started=%s upstream=%s\n' \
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
upstream_code="$(tr -d '[:space:]' < "$UPSTREAM_STATUS")"
printf 'reid_margin1_source_observed=%s status=%s\n' \
  "$(date --iso-8601=seconds)" "$upstream_code" >> "$LOG"
# 旧生成进程可能只因新增的参考指纹验收返回1；这里仍先严格检查生成摘要和数量。
"$PYTHON" - "$PSEUDO_ROOT/dataset_summary.json" <<'PY' >> "$LOG" 2>&1
import json
import sys
from pathlib import Path

summary = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
if not (
    summary.get("success") is True
    and summary.get("manual_ground_truth") is False
    and summary.get("minimum_mapping_margin_px") == 1.0
    and summary.get("crop_count", 0) >= 6000
    and summary.get("sessions", [])[0].get("reference_validation", {}).get(
        "exact_mapping_accuracy", 0
    ) >= 0.999
):
    raise RuntimeError("margin1源伪标签生成摘要未达到重组条件")
PY
if [[ "$?" != "0" ]]; then
  exit 2
fi
"$PYTHON" scripts/assemble_reid_pseudolabel_manifest.py \
  --pseudolabel-root "$PSEUDO_ROOT" --base-manifest "$BASE_MANIFEST" \
  --mapping-reference-npz "$REFERENCE" --output-dir "$OUTPUT_ROOT" \
  >> "$LOG" 2>&1 || exit $?
/usr/bin/time -v nice -n 10 "$PYTHON" scripts/validate_reid_pseudolabel_dataset.py \
  --dataset-root "$OUTPUT_ROOT" --minimum-pseudolabel-count 6000 \
  --forbidden-input-root "$DATA_ROOT/data/official_full/extracted/fig3_data/identification/oft_20cm_social" \
  >> "$LOG" 2>&1
code=$?
printf 'reid_margin1_assembly_finished=%s status=%s manifest=%s\n' \
  "$(date --iso-8601=seconds)" "$code" "$OUTPUT_ROOT/manifest.csv" >> "$LOG"
exit "$code"
