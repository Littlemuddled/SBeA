#!/usr/bin/env bash
set -uo pipefail

REPO_ROOT="${SBEA_CODE_ROOT:-/home/wk_workspace/code/SBeA}"
DATA_ROOT="${SBEA_DATA_ROOT:-/mnt/nas/rat_analyze/SBeA}"
PYTHON="${SBEA_PYTHON:-/home/miniconda3/envs/sbea/bin/python}"
SOURCE="$DATA_ROOT/data/official_full/extracted/fig3_data/identification/oft_50cm_id"
OUTPUT="$DATA_ROOT/data/official_full/prepared/reid_50cm_rebuilt_20260720"
PROTOCOL="$DATA_ROOT/data/official_full/prepared/reid_protocols/50cm_temporal_80_20_rebuilt_20260720"
LOG="$DATA_ROOT/logs/reid_50cm_rebuilt_20260720.log"
STATUS="$DATA_ROOT/logs/reid_50cm_rebuilt_20260720.status"
PID_FILE="$DATA_ROOT/logs/reid_50cm_rebuilt_20260720.pid"

finish() {
  local code=$?
  printf '%s\n' "$code" > "$STATUS.tmp"
  mv "$STATUS.tmp" "$STATUS"
}
trap finish EXIT
trap 'exit 143' TERM
trap 'exit 130' INT

cd "$REPO_ROOT"
mkdir -p "$OUTPUT" "$PROTOCOL" "$(dirname "$LOG")"
rm -f "$STATUS"
printf '%s\n' "$$" > "$PID_FILE"
printf 'reid_50cm_rebuild_started=%s old_mode000_files=2586 old_files_untouched=true\n' \
  "$(date --iso-8601=seconds)" >> "$LOG"
/usr/bin/time -v nice -n 10 "$PYTHON" scripts/prepare_reid_50cm_rebuilt.py \
  --source-root "$SOURCE" --output-root "$OUTPUT" \
  --protocol-output "$PROTOCOL" --image-size 224 --frame-stride 1 \
  --training-fraction 0.8 --fps 30 >> "$LOG" 2>&1
build_code=$?
if [[ "$build_code" != "0" ]]; then
  printf 'reid_50cm_rebuild_failed=%s\n' "$build_code" >> "$LOG"
  exit "$build_code"
fi
"$PYTHON" - "$OUTPUT" "$PROTOCOL" <<'PY' >> "$LOG" 2>&1
import csv
import sys
from pathlib import Path
import cv2

output, protocol = map(Path, sys.argv[1:])
images = sorted((output / "train").glob("*/*.jpg"))
if len(images) != 9000:
    raise RuntimeError(f"Rebuilt 50cm crop count is {len(images)}, expected 9000")
for index, path in enumerate(images, start=1):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None or image.shape[:2] != (224, 224) or float(image.std()) <= 1:
        raise RuntimeError(f"Invalid rebuilt 50cm crop: {path}")
    if index % 3000 == 0:
        print(f"rebuilt_50cm_images_validated={index}/9000", flush=True)
rows = list(csv.DictReader((protocol / "manifest.csv").open(encoding="utf-8")))
if len(rows) != 9000 or sum(row["split"] == "train" for row in rows) != 7200 \
        or sum(row["split"] == "val" for row in rows) != 1800:
    raise RuntimeError("Rebuilt 50cm temporal manifest count mismatch")
if len({Path(row["path"]).resolve() for row in rows}) != 9000:
    raise RuntimeError("Rebuilt 50cm temporal manifest has path overlap")
PY
validation_code=$?
printf 'reid_50cm_rebuild_finished=%s status=%s manifest=%s\n' \
  "$(date --iso-8601=seconds)" "$validation_code" "$PROTOCOL/manifest.csv" >> "$LOG"
exit "$validation_code"
