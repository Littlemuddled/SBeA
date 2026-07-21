#!/usr/bin/env bash
set -eo pipefail

source /home/miniconda3/etc/profile.d/conda.sh
conda activate sbea
cd /home/wk_workspace/code/SBeA

DATA_ROOT=/mnt/nas/rat_analyze/SBeA
VIDEO_ROOT="$DATA_ROOT/data/official_full/extracted/SM_fig1_data/gt_data"
CHECKPOINT="$DATA_ROOT/outputs/experiments/yolact_full_100k_20260718/checkpoint_iteration_0070000.pth"
SELECTION="$DATA_ROOT/outputs/experiments/yolact_full_100k_20260718/evaluation_checkpoint_selection/selection_report.json"
OUTPUT_ROOT="${SBEA_PUBLIC_COCA_SOURCE_ROOT:-$DATA_ROOT/outputs/experiments/yolact_selected70k_public_coca_sources_mined_20260720}"
LOG_ROOT="$DATA_ROOT/logs"
STATUS="$LOG_ROOT/yolact_selected70k_public_coca_sources_mined_20260720.status"
PID_FILE="$LOG_ROOT/yolact_selected70k_public_coca_sources_mined_20260720.pid"
MANIFEST="$OUTPUT_ROOT/coca_source_manifest.json"

mkdir -p "$OUTPUT_ROOT" "$LOG_ROOT"
echo $$ > "$PID_FILE"
rm -f "$STATUS"
trap 'code=$?; if [[ ! -f "$STATUS" ]]; then echo "$code" > "$STATUS"; fi' EXIT

for camera in 1 2 3 4; do
  output="$OUTPUT_ROOT/camera-$camera"
  log="$LOG_ROOT/yolact_selected70k_public_coca_mined_camera${camera}_20260720.log"
  camera_status="$LOG_ROOT/yolact_selected70k_public_coca_mined_camera${camera}_20260720.status"
  if [[ -f "$output/yolact_video_summary.json" ]]; then
    python - "$output/yolact_video_summary.json" <<'PY'
import json, sys
from pathlib import Path
p = Path(sys.argv[1])
d = json.loads(p.read_text())
assert d["success"] is True and d["frame_count"] == 1800 and d["animal_count"] == 2
assert d["checkpoint_metadata"]["format"] == "sbea_training_checkpoint"
assert d["source_mining_mode"] is True and d["valid_ranges"]
assert all((p.parent / name).is_file() and (p.parent / name).stat().st_size > 0 for name in d["output_files"])
PY
    echo 0 > "$camera_status"
    continue
  fi
  if [[ -d "$output" ]] && [[ -n "$(find "$output" -mindepth 1 -print -quit)" ]]; then
    echo "Refusing to mix with incomplete camera output: $output" >&2
    exit 1
  fi
  mkdir -p "$output"
  rm -f "$camera_status"
  set +e
  /usr/bin/time -v python scripts/run_official_yolact_video.py \
    --repo /home/wk_workspace/code/SBeA \
    --checkpoint "$CHECKPOINT" \
    --video "$VIDEO_ROOT/valid_seg-1-mouse-day1-camera-$camera.avi" \
    --output-dir "$output" \
    --start-frame 0 \
    --frame-count 1800 \
    --animal-count 2 \
    --threshold 0.05 \
    --source-mining-mode \
    --minimum-valid-fraction 0.5 \
    --minimum-valid-run-length 18 \
    --maximum-source-mask-iou 0.05 \
    --device cuda:0 >"$log" 2>&1
  code=$?
  set -e
  echo "$code" > "$camera_status"
  if [[ "$code" -ne 0 ]]; then
    exit "$code"
  fi
done

if [[ -f "$MANIFEST" ]]; then
  python - "$MANIFEST" <<'PY'
import sys
from pathlib import Path
from sbea_linux.data_tools.coca_sources import load_coca_source_manifest
sources, plans, summary = load_coca_source_manifest(Path(sys.argv[1]))
assert len(sources) == 4 and len(plans) == 2040
assert summary["split_session_overlap"] is False
PY
else
  python scripts/build_public_coca_manifest.py \
    --video-root "$VIDEO_ROOT" \
    --prediction-root "$OUTPUT_ROOT" \
    --selection-report "$SELECTION" \
    --output "$MANIFEST" \
    >"$LOG_ROOT/build_public_coca_manifest_20260720.log" 2>&1
fi

echo 0 > "$STATUS"
printf 'success=true\noutput_root=%s\nmanifest=%s\n' "$OUTPUT_ROOT" "$MANIFEST"
