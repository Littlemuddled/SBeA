#!/usr/bin/env bash
set -uo pipefail

REPO_ROOT="${SBEA_CODE_ROOT:-/home/wk_workspace/code/SBeA}"
DATA_ROOT="${SBEA_DATA_ROOT:-/mnt/nas/rat_analyze/SBeA}"
PYTHON="${SBEA_PYTHON:-/home/miniconda3/envs/sbea/bin/python}"
SOURCE="$DATA_ROOT/data/official_full/extracted/fig3_data/identification/oft_20cm_id"
OUTPUT="$DATA_ROOT/data/official_full/prepared/reid_20cm_rebuilt_20260720"
TEMPORAL="$DATA_ROOT/data/official_full/prepared/reid_protocols/20cm_temporal_80_20_rebuilt_20260720"
EXTERNAL="$DATA_ROOT/data/official_full/prepared/reid_protocols/20cm_external_test_rebuilt_20260720"
LOG="$DATA_ROOT/logs/reid_20cm_rebuilt_20260720.log"
STATUS="$DATA_ROOT/logs/reid_20cm_rebuilt_20260720.status"
PID_FILE="$DATA_ROOT/logs/reid_20cm_rebuilt_20260720.pid"

finish() {
  local code=$?
  printf '%s\n' "$code" > "$STATUS.tmp"
  mv "$STATUS.tmp" "$STATUS"
}
trap finish EXIT
trap 'exit 143' TERM
trap 'exit 130' INT

cd "$REPO_ROOT"
mkdir -p "$OUTPUT" "$TEMPORAL" "$EXTERNAL" "$(dirname "$LOG")"
rm -f "$STATUS"
printf '%s\n' "$$" > "$PID_FILE"
printf 'reid_20cm_rebuild_started=%s old_mode000_files_untouched=true\n' \
  "$(date --iso-8601=seconds)" >> "$LOG"
# 低CPU/IO优先级保证并行ReID特征蒸馏的数据读取优先；本任务本身不使用GPU。
/usr/bin/time -v ionice -c 3 nice -n 15 "$PYTHON" \
  scripts/prepare_reid_domain_rebuilt.py \
  --source-root "$SOURCE" --output-root "$OUTPUT" \
  --temporal-output "$TEMPORAL" --external-output "$EXTERNAL" \
  --domain-name "public_20cm_single_mouse_20220822_rebuilt" \
  --image-size 224 --frame-stride 1 --training-fraction 0.8 --fps 30 \
  >> "$LOG" 2>&1
build_code=$?
if [[ "$build_code" != "0" ]]; then
  printf 'reid_20cm_rebuild_failed=%s\n' "$build_code" >> "$LOG"
  exit "$build_code"
fi

"$PYTHON" - "$OUTPUT" "$TEMPORAL" "$EXTERNAL" <<'PY' >> "$LOG" 2>&1
import csv
import json
import sys
from pathlib import Path
import cv2

output, temporal, external = map(Path, sys.argv[1:])
images = sorted((output / "train").glob("*/*.jpg"))
if len(images) != 9000:
    raise RuntimeError(f"Rebuilt 20cm crop count is {len(images)}, expected 9000")
for index, path in enumerate(images, start=1):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None or image.shape[:2] != (224, 224) or float(image.std()) <= 1:
        raise RuntimeError(f"Invalid rebuilt 20cm crop: {path}")
    if index % 3000 == 0:
        print(f"rebuilt_20cm_images_validated={index}/9000", flush=True)
temporal_rows = list(csv.DictReader((temporal / "manifest.csv").open()))
external_rows = list(csv.DictReader((external / "manifest.csv").open()))
if len(temporal_rows) != 9000 or sum(r["split"] == "train" for r in temporal_rows) != 7200 \
        or sum(r["split"] == "val" for r in temporal_rows) != 1800:
    raise RuntimeError("Rebuilt 20cm temporal manifest count mismatch")
if len(external_rows) != 9000 or {r["split"] for r in external_rows} != {"test"}:
    raise RuntimeError("Rebuilt 20cm external test manifest contract mismatch")
if {Path(r["path"]).resolve() for r in external_rows} != set(images):
    raise RuntimeError("Rebuilt 20cm external manifest does not cover every crop exactly once")
summary = json.loads((external / "dataset_summary.json").read_text())
if summary.get("used_for_training") is not False \
        or summary.get("used_for_epoch_selection") is not False:
    raise RuntimeError("Rebuilt 20cm external summary permits training or selection")
PY
validation_code=$?
printf 'reid_20cm_rebuild_finished=%s status=%s external_manifest=%s\n' \
  "$(date --iso-8601=seconds)" "$validation_code" "$EXTERNAL/manifest.csv" >> "$LOG"
exit "$validation_code"
