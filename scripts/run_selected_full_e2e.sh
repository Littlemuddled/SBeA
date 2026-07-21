#!/usr/bin/env bash
set -uo pipefail

# 等全部独立长训与评价自然结束，验证选模门禁和权重哈希后，运行严格的公开900帧端到端
# Python流程。任一模型不达标时物化器返回非零，本脚本不会启动下游，也不会用作者模型
# 偷换候选模型。四路消融可包含真实质量失败组合，但必须完整执行并保留诊断报告。
REPO_ROOT="${SBEA_CODE_ROOT:-/home/wk_workspace/code/SBeA}"
DATA_ROOT="${SBEA_DATA_ROOT:-/mnt/nas/rat_analyze/SBeA}"
PYTHON="${SBEA_PYTHON:-/home/miniconda3/envs/sbea/bin/python}"
YOLACT_SELECTION="${SBEA_YOLACT_SELECTION_REPORT:-$DATA_ROOT/outputs/experiments/yolact_selection_recovered_20260720/selection_report.json}"
DATE_TAG="${SBEA_SELECTED_DATE_TAG:-20260719}"
CONFIG_ROOT="$DATA_ROOT/configs/official_selected_full_e2e_$DATE_TAG"
CONFIG="$CONFIG_ROOT/official_selected_full_e2e_$DATE_TAG.yaml"
PROVENANCE="$CONFIG_ROOT/selected_model_provenance.json"
OUTPUT_ROOT="$DATA_ROOT/outputs/official_selected_full_e2e_$DATE_TAG"
CACHE_ROOT="$DATA_ROOT/cache/official_selected_full_e2e_$DATE_TAG"
STATUS="$DATA_ROOT/logs/official_selected_full_e2e_$DATE_TAG.status"
LOG="$DATA_ROOT/logs/official_selected_full_e2e_$DATE_TAG.log"
PID_FILE="$DATA_ROOT/logs/official_selected_full_e2e_$DATE_TAG.pid"
VISTR_STATUS="$DATA_ROOT/logs/vistr_faithful_full_20260719.status"
VISTR_PID_FILE="$DATA_ROOT/logs/vistr_faithful_full_20260719.pid"
MONITOR_ROOT="$OUTPUT_ROOT/monitoring"
MONITOR_STOP="$MONITOR_ROOT/resource_monitor.stop"
MONITOR_STATUS="$MONITOR_ROOT/resource_monitor.status"
MONITOR_PID=""

finish() {
  local shell_status=$?
  local final_status="$shell_status"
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

cd "$REPO_ROOT"
mkdir -p "$CONFIG_ROOT" "$OUTPUT_ROOT" "$CACHE_ROOT" "$MONITOR_ROOT" "$(dirname "$LOG")"
rm -f "$STATUS"
printf '%s\n' "$$" > "$PID_FILE"
printf 'selected_e2e_wait_started=%s vistr_status=%s\n' \
  "$(date --iso-8601=seconds)" "$VISTR_STATUS" >> "$LOG"

while [[ ! -s "$VISTR_STATUS" ]]; do
  if [[ ! -s "$VISTR_PID_FILE" ]]; then
    printf 'missing_vistr_pid_file=%s\n' "$VISTR_PID_FILE" >> "$LOG"
    exit 3
  fi
  vistr_pid="$(tr -d '[:space:]' < "$VISTR_PID_FILE")"
  if [[ ! "$vistr_pid" =~ ^[0-9]+$ ]] || ! kill -0 "$vistr_pid" 2>/dev/null; then
    printf 'vistr_process_disappeared_without_status pid=%s\n' "$vistr_pid" >> "$LOG"
    exit 3
  fi
  sleep 30
done

# 状态值原样记录。非零质量状态不能直接当成功，但各独立任务会继续；最终是否允许运行由
# 对应JSON门禁逐项决定，而不是只看一个shell返回码。
for pair in \
  "yolact_train=$DATA_ROOT/logs/yolact_full_100k_20260718.status" \
  "yolact_selection=$DATA_ROOT/logs/yolact_checkpoint_selection_20260718.status" \
  "four_way_ablation=$DATA_ROOT/logs/rec11_vistr_dlc_2x2_20260718.status" \
  "reid=$DATA_ROOT/logs/reid_imagenet_protocols_20260718.status" \
  "dlc=$DATA_ROOT/logs/dlc_camera_holdout_full_20260719.status" \
  "vistr=$VISTR_STATUS"; do
  name="${pair%%=*}"
  path="${pair#*=}"
  if [[ ! -s "$path" ]]; then
    printf 'missing_upstream_status name=%s path=%s\n' "$name" "$path" >> "$LOG"
    exit 3
  fi
  printf 'upstream_status name=%s code=%s path=%s\n' \
    "$name" "$(tr -d '[:space:]' < "$path")" "$path" >> "$LOG"
done

"$PYTHON" scripts/materialize_selected_e2e_config.py \
  --template-config "$REPO_ROOT/configs/official_full_from_initial_e2e.yaml" \
  --output-config "$CONFIG" \
  --provenance-output "$PROVENANCE" \
  --project-name "official_selected_full_e2e_$DATE_TAG" \
  --output-root "$OUTPUT_ROOT" \
  --cache-root "$CACHE_ROOT" \
  --output-stem "rec11-A1A2-20220803-selected-full-e2e" \
  --yolact-selection-report "$YOLACT_SELECTION" \
  --vistr-selection-report "$DATA_ROOT/outputs/experiments/vistr_faithful_coco_r101_30e_20260719/checkpoint_selection/selection_report.json" \
  --dlc-selection-report "$DATA_ROOT/outputs/experiments/dlc_camera_holdout_cam123_to_cam4_20260719/selection/selection_summary.json" \
  --dlc-quality-report "$DATA_ROOT/outputs/experiments/dlc_camera_holdout_cam123_to_cam4_20260719/quality_gate/comparison_summary.json" \
  --reid-aggregate-report "$DATA_ROOT/outputs/experiments/reid_imagenet_protocols_20260718/aggregate/reid_protocol_report.json" \
  --reid-quality-report "$DATA_ROOT/outputs/experiments/reid_imagenet_protocols_20260718/quality_gate/reid_protocol_quality_gate.json" \
  --ablation-report "$DATA_ROOT/outputs/ablations/rec11_vistr_dlc_2x2_20260718/four_way_reconstruction_report.json" \
  --coca-dataset-root "$DATA_ROOT/data/official_full/extracted/SM_fig1_data/SBM-VIS-VIStR-12" \
  --device cuda:0 >> "$LOG" 2>&1
materialize_code=$?
printf 'selected_config_materialization_finished=%s status=%s config=%s\n' \
  "$(date --iso-8601=seconds)" "$materialize_code" "$CONFIG" >> "$LOG"
if [[ "$materialize_code" != "0" ]]; then
  exit "$materialize_code"
fi

rm -f "$MONITOR_STOP" "$MONITOR_STATUS"
"$PYTHON" scripts/monitor_resources.py \
  --output-csv "$MONITOR_ROOT/resource_samples.csv" \
  --project-root "$OUTPUT_ROOT" \
  --stop-file "$MONITOR_STOP" \
  --completion-status "$MONITOR_STATUS" \
  --interval-seconds 10 >> "$LOG" 2>&1 &
MONITOR_PID=$!

/usr/bin/time -v "$PYTHON" scripts/run_pipeline.py \
  --config "$CONFIG" --device cuda:0 >> "$LOG" 2>&1
pipeline_code=$?
printf 'selected_pipeline_finished=%s status=%s\n' \
  "$(date --iso-8601=seconds)" "$pipeline_code" >> "$LOG"
if [[ "$pipeline_code" != "0" ]]; then
  exit "$pipeline_code"
fi

"$PYTHON" scripts/validate_visual_outputs.py \
  --output-dir "$OUTPUT_ROOT" \
  --required-stages "preflight,sync_check,segmentation,pose2d,reconstruction,identity,quality_report,social_features,behavior_l1,behavior_l2_init,behavior_l2_aca,behavior_map" \
  --output-json "$OUTPUT_ROOT/VISUAL_ACCEPTANCE_REPORT.json" >> "$LOG" 2>&1
visual_code=$?
if [[ "$visual_code" != "0" ]]; then
  exit "$visual_code"
fi

# 最终审计需要已汇总的资源报告，因此在审计前正常通知监控器结束并等待它写状态。
touch "$MONITOR_STOP"
wait "$MONITOR_PID"
monitor_code=$?
MONITOR_PID=""
if [[ "$monitor_code" != "0" ]]; then
  printf 'selected_resource_monitor_failed=%s\n' "$monitor_code" >> "$LOG"
  exit "$monitor_code"
fi
"$PYTHON" scripts/summarize_resources.py \
  --input-csv "$MONITOR_ROOT/resource_samples.csv" \
  --output-dir "$MONITOR_ROOT" >> "$LOG" 2>&1 || exit $?

"$PYTHON" scripts/audit_official_full_e2e.py \
  --config "$CONFIG" --output-root "$OUTPUT_ROOT" >> "$LOG" 2>&1
audit_code=$?
printf 'selected_final_audit_finished=%s status=%s report=%s\n' \
  "$(date --iso-8601=seconds)" "$audit_code" "$OUTPUT_ROOT/FINAL_EFFECT_REPORT.json" >> "$LOG"
exit "$audit_code"
