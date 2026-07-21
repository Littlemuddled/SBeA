#!/usr/bin/env bash
set -uo pipefail

# 将本轮选中的YOLACT、Python COCA VisTR、DLC和ReID接入同一900帧公开四视角记录，
# 再从新生成的带身份id3d.mat运行行为切分、官方DTAK、聚类和15-seed共识图谱。
REPO_ROOT="${SBEA_CODE_ROOT:-/home/wk_workspace/code/SBeA}"
DATA_ROOT="${SBEA_DATA_ROOT:-/mnt/nas/rat_analyze/SBeA}"
PYTHON="${SBEA_PYTHON:-/home/miniconda3/envs/sbea/bin/python}"
DATE_TAG="20260720"
UPSTREAM_STATUS="$DATA_ROOT/logs/rec11_python_coca_vistr_dlc_2x2_$DATE_TAG.status"
UPSTREAM_PID_FILE="$DATA_ROOT/logs/rec11_python_coca_vistr_dlc_2x2_$DATE_TAG.pid"
VISTR_ROOT="$DATA_ROOT/outputs/experiments/vistr_python_coca_selected_dataset_30e_$DATE_TAG"
YOLACT_SELECTION="${SBEA_YOLACT_SELECTION_REPORT:-$DATA_ROOT/outputs/experiments/yolact_selection_recovered_20260720/selection_report.json}"
VISTR_SELECTION="$VISTR_ROOT/checkpoint_selection/selection_report.json"
VISTR_EXTERNAL="$VISTR_ROOT/external_official_test/quality_gate/vistr_external_test_report.json"
COCA_SELECTION="$DATA_ROOT/outputs/experiments/python_coca_dataset_selection_$DATE_TAG/coca_dataset_selection_report.json"
COCA_ROOT_FILE="$DATA_ROOT/outputs/experiments/python_coca_dataset_selection_$DATE_TAG/selected_dataset_root.txt"
DLC_ROOT="$DATA_ROOT/outputs/experiments/dlc_camera_holdout_cuda_repair_after_reid_20260719"
REID_ROOT="$DATA_ROOT/outputs/experiments/reid_repair_final_20260719"
ABLATION_ROOT="$DATA_ROOT/outputs/ablations/rec11_python_coca_vistr_dlc_2x2_$DATE_TAG"
CONFIG_ROOT="$DATA_ROOT/configs/official_python_coca_selected_full_e2e_$DATE_TAG"
CONFIG="$CONFIG_ROOT/official_python_coca_selected_full_e2e_$DATE_TAG.yaml"
PROVENANCE="$CONFIG_ROOT/selected_model_provenance.json"
OUTPUT_ROOT="$DATA_ROOT/outputs/official_python_coca_selected_full_e2e_$DATE_TAG"
CACHE_ROOT="$DATA_ROOT/cache/official_python_coca_selected_full_e2e_$DATE_TAG"
STATUS="$DATA_ROOT/logs/official_python_coca_selected_full_e2e_$DATE_TAG.status"
LOG="$DATA_ROOT/logs/official_python_coca_selected_full_e2e_$DATE_TAG.log"
PID_FILE="$DATA_ROOT/logs/official_python_coca_selected_full_e2e_$DATE_TAG.pid"
MONITOR_ROOT="$OUTPUT_ROOT/monitoring"
MONITOR_STOP="$MONITOR_ROOT/resource_monitor.stop"
MONITOR_STATUS="$MONITOR_ROOT/resource_monitor.status"
MONITOR_PID=""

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
mkdir -p "$CONFIG_ROOT" "$OUTPUT_ROOT" "$CACHE_ROOT" "$MONITOR_ROOT" \
  "$(dirname "$STATUS")"
rm -f "$STATUS"
printf '%s\n' "$$" > "$PID_FILE"
printf 'python_coca_final_e2e_wait_started=%s upstream=%s\n' \
  "$(date --iso-8601=seconds)" "$UPSTREAM_STATUS" >> "$LOG"
while [[ ! -s "$UPSTREAM_STATUS" ]]; do
  if [[ ! -s "$UPSTREAM_PID_FILE" ]]; then
    printf 'missing_python_coca_ablation_pid=%s\n' "$UPSTREAM_PID_FILE" >> "$LOG"
    exit 3
  fi
  upstream_pid="$(tr -d '[:space:]' < "$UPSTREAM_PID_FILE")"
  if [[ ! "$upstream_pid" =~ ^[0-9]+$ ]] || ! kill -0 "$upstream_pid" 2>/dev/null; then
    printf 'python_coca_ablation_disappeared_without_status pid=%s\n' \
      "$upstream_pid" >> "$LOG"
    exit 3
  fi
  sleep 30
done
ablation_code="$(tr -d '[:space:]' < "$UPSTREAM_STATUS")"
printf 'python_coca_ablation_observed=%s status=%s\n' \
  "$(date --iso-8601=seconds)" "$ablation_code" >> "$LOG"
# 消融状态2表示四组中有质量较差组合；只要四组真实完成，最终选中组合仍应继续接受
# 自己的严格3D门禁。其他错误码表示执行或输入失败，不能继续。
if [[ "$ablation_code" != "0" && "$ablation_code" != "2" ]]; then
  exit "$ablation_code"
fi

for required in "$VISTR_SELECTION" "$VISTR_EXTERNAL" "$COCA_SELECTION" \
  "$COCA_ROOT_FILE" "$DLC_ROOT/selection/selection_summary.json" \
  "$DLC_ROOT/quality_gate/comparison_summary.json" \
  "$REID_ROOT/cross_session_50cm_to_20cm/quality_gate/reid_repair_final_report.json" \
  "$ABLATION_ROOT/four_way_reconstruction_report.json"; do
  if [[ ! -s "$required" ]]; then
    printf 'missing_python_coca_final_input=%s\n' "$required" >> "$LOG"
    exit 3
  fi
done
selected_coca_root="$(tr -d '\r\n' < "$COCA_ROOT_FILE")"
if [[ -z "$selected_coca_root" || ! -d "$selected_coca_root" ]]; then
  printf 'invalid_selected_python_coca_root=%s\n' "$selected_coca_root" >> "$LOG"
  exit 3
fi

for pair in \
  "yolact_train=$DATA_ROOT/logs/yolact_full_100k_20260718.status" \
  "yolact_selection=$DATA_ROOT/logs/yolact_checkpoint_selection_20260718.status" \
  "python_coca_vistr=$DATA_ROOT/logs/vistr_python_coca_selected_dataset_30e_$DATE_TAG.status" \
  "reid=$DATA_ROOT/logs/reid_repair_finalize_20260719.status" \
  "dlc=$DATA_ROOT/logs/dlc_camera_holdout_cuda_repair_after_reid_20260719.status" \
  "four_way_ablation=$UPSTREAM_STATUS"; do
  name="${pair%%=*}"
  path="${pair#*=}"
  if [[ ! -s "$path" ]]; then
    printf 'missing_python_coca_upstream_status name=%s path=%s\n' "$name" "$path" >> "$LOG"
    exit 3
  fi
  printf 'python_coca_upstream_status name=%s code=%s path=%s\n' \
    "$name" "$(tr -d '[:space:]' < "$path")" "$path" >> "$LOG"
done

"$PYTHON" scripts/materialize_selected_e2e_config.py \
  --template-config "$REPO_ROOT/configs/official_full_from_initial_e2e.yaml" \
  --output-config "$CONFIG" --provenance-output "$PROVENANCE" \
  --project-name "official_python_coca_selected_full_e2e_$DATE_TAG" \
  --output-root "$OUTPUT_ROOT" --cache-root "$CACHE_ROOT" \
  --output-stem "rec11-A1A2-20220803-python-coca-selected-full-e2e" \
  --yolact-selection-report "$YOLACT_SELECTION" \
  --vistr-selection-report "$VISTR_SELECTION" \
  --vistr-external-test-report "$VISTR_EXTERNAL" \
  --dlc-selection-report "$DLC_ROOT/selection/selection_summary.json" \
  --dlc-quality-report "$DLC_ROOT/quality_gate/comparison_summary.json" \
  --reid-final-report "$REID_ROOT/cross_session_50cm_to_20cm/quality_gate/reid_repair_final_report.json" \
  --ablation-report "$ABLATION_ROOT/four_way_reconstruction_report.json" \
  --coca-dataset-root "$selected_coca_root" \
  --coca-dataset-selection-report "$COCA_SELECTION" \
  --device cuda:0 >> "$LOG" 2>&1
materialize_code=$?
printf 'python_coca_config_materialization_finished=%s status=%s config=%s\n' \
  "$(date --iso-8601=seconds)" "$materialize_code" "$CONFIG" >> "$LOG"
if [[ "$materialize_code" != "0" ]]; then
  exit "$materialize_code"
fi

rm -f "$MONITOR_STOP" "$MONITOR_STATUS"
"$PYTHON" scripts/monitor_resources.py \
  --output-csv "$MONITOR_ROOT/resource_samples.csv" \
  --project-root "$OUTPUT_ROOT" --stop-file "$MONITOR_STOP" \
  --completion-status "$MONITOR_STATUS" --interval-seconds 10 >> "$LOG" 2>&1 &
MONITOR_PID=$!

/usr/bin/time -v "$PYTHON" scripts/run_pipeline.py \
  --config "$CONFIG" --device cuda:0 >> "$LOG" 2>&1
pipeline_code=$?
printf 'python_coca_selected_pipeline_finished=%s status=%s\n' \
  "$(date --iso-8601=seconds)" "$pipeline_code" >> "$LOG"
if [[ "$pipeline_code" != "0" ]]; then
  exit "$pipeline_code"
fi

"$PYTHON" scripts/validate_visual_outputs.py \
  --output-dir "$OUTPUT_ROOT" \
  --required-stages "preflight,sync_check,segmentation,pose2d,reconstruction,identity,quality_report,social_features,behavior_l1,behavior_l2_init,behavior_l2_aca,behavior_map,behavior_consensus" \
  --output-json "$OUTPUT_ROOT/VISUAL_ACCEPTANCE_REPORT.json" >> "$LOG" 2>&1 || exit $?

touch "$MONITOR_STOP"
wait "$MONITOR_PID"
monitor_code=$?
MONITOR_PID=""
if [[ "$monitor_code" != "0" ]]; then
  printf 'python_coca_resource_monitor_failed=%s\n' "$monitor_code" >> "$LOG"
  exit "$monitor_code"
fi
"$PYTHON" scripts/summarize_resources.py \
  --input-csv "$MONITOR_ROOT/resource_samples.csv" \
  --output-dir "$MONITOR_ROOT" >> "$LOG" 2>&1 || exit $?

"$PYTHON" scripts/audit_official_full_e2e.py \
  --config "$CONFIG" --output-root "$OUTPUT_ROOT" >> "$LOG" 2>&1
audit_code=$?
printf 'python_coca_final_audit_finished=%s status=%s report=%s\n' \
  "$(date --iso-8601=seconds)" "$audit_code" \
  "$OUTPUT_ROOT/FINAL_EFFECT_REPORT.json" >> "$LOG"
exit "$audit_code"
