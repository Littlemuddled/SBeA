#!/usr/bin/env bash
set -uo pipefail

# Python COCA链的四路3D消融。该任务只在“YOLACT源mask -> Python COCA -> VisTR”
# 的valid选模和作者公开test门禁均通过后启动；所有输出使用独立目录，不覆盖忠实基线。
REPO_ROOT="${SBEA_CODE_ROOT:-/home/wk_workspace/code/SBeA}"
DATA_ROOT="${SBEA_DATA_ROOT:-/mnt/nas/rat_analyze/SBeA}"
PYTHON="${SBEA_PYTHON:-/home/miniconda3/envs/sbea/bin/python}"
RUN_TAG="selected_dataset_30e_20260720"
UPSTREAM_STATUS="$DATA_ROOT/logs/vistr_python_coca_$RUN_TAG.status"
UPSTREAM_PID_FILE="$DATA_ROOT/logs/vistr_python_coca_$RUN_TAG.pid"
VISTR_ROOT="$DATA_ROOT/outputs/experiments/vistr_python_coca_$RUN_TAG"
VISTR_SELECTION="$VISTR_ROOT/checkpoint_selection/selection_report.json"
VISTR_EXTERNAL="$VISTR_ROOT/external_official_test/quality_gate/vistr_external_test_report.json"
DLC_ROOT="$DATA_ROOT/outputs/experiments/dlc_camera_holdout_cuda_repair_after_reid_20260719"
DLC_SELECTION="$DLC_ROOT/selection/selection_summary.json"
CONFIG_ROOT="$DATA_ROOT/configs/python_coca_selected_reconstruction_ablation_20260720"
CONFIG="$CONFIG_ROOT/python_coca_selected_reconstruction_ablation_20260720.yaml"
PROVENANCE="$CONFIG_ROOT/model_provenance.json"
INPUT_ROOT="$DATA_ROOT/outputs/ablations/python_coca_selected_model_inputs_20260720"
CACHE_ROOT="$DATA_ROOT/cache/python_coca_selected_model_inputs_20260720"
OUTPUT_ROOT="$DATA_ROOT/outputs/ablations/rec11_python_coca_vistr_dlc_2x2_20260720"
STATUS="$DATA_ROOT/logs/rec11_python_coca_vistr_dlc_2x2_20260720.status"
LOG="$DATA_ROOT/logs/rec11_python_coca_vistr_dlc_2x2_20260720.log"
PID_FILE="$DATA_ROOT/logs/rec11_python_coca_vistr_dlc_2x2_20260720.pid"
MONITOR_ROOT="$OUTPUT_ROOT/monitoring"
MONITOR_STOP="$MONITOR_ROOT/resource_monitor.stop"
MONITOR_PID=""

# TensorFlow 2.10所需的CUDA 11动态库由Conda和PyTorch环境提供，只影响本任务。
ENV_PREFIX="$(dirname "$(dirname "$PYTHON")")"
PYTHON_ABI="$("$PYTHON" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
export LD_LIBRARY_PATH="$ENV_PREFIX/lib:$ENV_PREFIX/lib/python$PYTHON_ABI/site-packages/torch/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export TF_FORCE_GPU_ALLOW_GROWTH=true

finish() {
  local shell_status=$?
  local final_status="$shell_status"
  set +e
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

cd "$REPO_ROOT"
mkdir -p "$CONFIG_ROOT" "$INPUT_ROOT" "$CACHE_ROOT" "$OUTPUT_ROOT" \
  "$MONITOR_ROOT" "$(dirname "$STATUS")"
rm -f "$STATUS"
printf '%s\n' "$$" > "$PID_FILE"
printf 'python_coca_ablation_wait_started=%s upstream=%s\n' \
  "$(date --iso-8601=seconds)" "$UPSTREAM_STATUS" >> "$LOG"
while [[ ! -s "$UPSTREAM_STATUS" ]]; do
  if [[ ! -s "$UPSTREAM_PID_FILE" ]]; then
    printf 'missing_python_coca_vistr_pid=%s\n' "$UPSTREAM_PID_FILE" >> "$LOG"
    exit 3
  fi
  upstream_pid="$(tr -d '[:space:]' < "$UPSTREAM_PID_FILE")"
  if [[ ! "$upstream_pid" =~ ^[0-9]+$ ]] || ! kill -0 "$upstream_pid" 2>/dev/null; then
    printf 'python_coca_vistr_disappeared_without_status pid=%s\n' \
      "$upstream_pid" >> "$LOG"
    exit 3
  fi
  sleep 30
done
upstream_code="$(tr -d '[:space:]' < "$UPSTREAM_STATUS")"
printf 'python_coca_vistr_observed=%s status=%s\n' \
  "$(date --iso-8601=seconds)" "$upstream_code" >> "$LOG"
if [[ "$upstream_code" != "0" ]]; then
  printf 'python_coca_vistr_quality_gate_not_met=%s\n' "$upstream_code" >> "$LOG"
  exit 2
fi

for required in "$VISTR_SELECTION" "$VISTR_EXTERNAL" "$DLC_SELECTION"; do
  if [[ ! -s "$required" ]]; then
    printf 'missing_python_coca_ablation_input=%s\n' "$required" >> "$LOG"
    exit 3
  fi
done

# 外部test报告必须明确通过，避免只凭上游shell状态选择模型。
"$PYTHON" - "$VISTR_EXTERNAL" <<'PY' >> "$LOG" 2>&1
import json
import sys
from pathlib import Path

report = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
if not (
    report.get("success") is True
    and report.get("quality_passed") is True
    and report.get("test_used_for_selection") is False
    and report.get("external_test_performed_after_valid_selection") is True
):
    raise RuntimeError("Python COCA VisTR external test contract did not pass")
PY
if [[ "$?" != "0" ]]; then
  exit 3
fi

rm -f "$MONITOR_STOP" "$MONITOR_ROOT/resource_monitor.status"
"$PYTHON" scripts/monitor_resources.py \
  --output-csv "$MONITOR_ROOT/resource_samples.csv" \
  --project-root "$OUTPUT_ROOT" --stop-file "$MONITOR_STOP" \
  --completion-status "$MONITOR_ROOT/resource_monitor.status" \
  --interval-seconds 10 >> "$LOG" 2>&1 &
MONITOR_PID=$!

"$PYTHON" scripts/materialize_ablation_input_config.py \
  --template-config "$REPO_ROOT/configs/official_full_from_initial_e2e.yaml" \
  --output-config "$CONFIG" --provenance-output "$PROVENANCE" \
  --project-name python_coca_selected_reconstruction_ablation_20260720 \
  --output-root "$INPUT_ROOT" --cache-root "$CACHE_ROOT" \
  --output-stem rec11-A1A2-20220803-python-coca-selected-ablation-input \
  --vistr-selection-report "$VISTR_SELECTION" \
  --dlc-selection-report "$DLC_SELECTION" --device cuda:0 >> "$LOG" 2>&1 || exit $?

/usr/bin/time -v "$PYTHON" scripts/run_pipeline.py \
  --config "$CONFIG" --device cuda:0 >> "$LOG" 2>&1 || exit $?
"$PYTHON" scripts/validate_visual_outputs.py \
  --output-dir "$INPUT_ROOT" \
  --required-stages "preflight,sync_check,segmentation,pose2d" \
  --output-json "$INPUT_ROOT/VISUAL_ACCEPTANCE_REPORT.json" >> "$LOG" 2>&1 || exit $?

selected_dlc="$(tr -d '\r\n' < "$DLC_ROOT/selection/selected_checkpoint_prefix.txt")"
if [[ -z "$selected_dlc" || ! -s "$selected_dlc.index" || ! -s "$selected_dlc.meta" ]]; then
  printf 'invalid_python_coca_dlc_checkpoint=%s\n' "$selected_dlc" >> "$LOG"
  exit 3
fi

/usr/bin/time -v "$PYTHON" scripts/run_rec11_four_way_ablation.py \
  --repo "$REPO_ROOT" \
  --author-segmentation-root "$DATA_ROOT/data/official_minimal/fig2_pose_tracking_rec11" \
  --current-segmentation-root "$INPUT_ROOT/stages/segmentation" \
  --author-pose-root "$DATA_ROOT/outputs/official_minimal/rec11/dlc_video_30s" \
  --current-pose-root "$INPUT_ROOT/stages/pose2d" \
  --author-dlc-checkpoint "$DATA_ROOT/models/official/fig2/dlc/snapshot-1030000" \
  --current-dlc-checkpoint "$selected_dlc" \
  --video-pattern "$DATA_ROOT/data/official_minimal/fig2_pose_tracking_rec11/rec11-A1A2-20220803-camera-{camera}.avi" \
  --calibration "$DATA_ROOT/data/official_minimal/fig2_pose_tracking_rec11/rec11-A1A2-20220803-caliParas.mat" \
  --corrected-identity-csv "$DATA_ROOT/data/official_minimal/fig2_pose_tracking_rec11/rec11-A1A2-20220803-corrpredid.csv" \
  --reference-id3d "$DATA_ROOT/outputs/official_minimal/rec11/reconstruction_30s/rec11-A1A2-20220803-id3d.mat" \
  --output-root "$OUTPUT_ROOT" --device cuda:0 --frame-count 900 \
  --pose-video-frames 900 --max-mean-reprojection 100 >> "$LOG" 2>&1
ablation_code=$?
printf 'python_coca_ablation_finished=%s status=%s report=%s\n' \
  "$(date --iso-8601=seconds)" "$ablation_code" \
  "$OUTPUT_ROOT/four_way_reconstruction_report.json" >> "$LOG"
exit "$ablation_code"
