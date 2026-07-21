#!/usr/bin/env bash
set -uo pipefail

# 公开900帧完整Python链的 operational baseline：
# - YOLACT、VisTR、DLC及四路3D仍采用本轮独立复现/选优证据；
# - ReID明确使用作者公开50cm模型，先逐张量核对Linux部署副本，再核验同域公开valid；
# - 该路径用于验证完整工程能产生带身份3D、DTAK、聚类和图谱，绝不冒充从公开10%数据重训成果。
REPO_ROOT="${SBEA_CODE_ROOT:-/home/wk_workspace/code/SBeA}"
DATA_ROOT="${SBEA_DATA_ROOT:-/mnt/nas/rat_analyze/SBeA}"
PYTHON="${SBEA_PYTHON:-/home/miniconda3/envs/sbea/bin/python}"
DATE_TAG="${SBEA_OPERATIONAL_DATE_TAG:-20260720}"
UPSTREAM_STATUS="$DATA_ROOT/logs/rec11_vistr_dlc_2x2_repaired_20260720.status"
UPSTREAM_PID_FILE="$DATA_ROOT/logs/rec11_vistr_dlc_2x2_repaired_20260720.pid"
CONFIG_ROOT="$DATA_ROOT/configs/official_author_reid_operational_full_e2e_$DATE_TAG"
CONFIG="$CONFIG_ROOT/official_author_reid_operational_full_e2e_$DATE_TAG.yaml"
PROVENANCE="$CONFIG_ROOT/selected_model_provenance.json"
OUTPUT_ROOT="$DATA_ROOT/outputs/official_author_reid_operational_full_e2e_$DATE_TAG"
CACHE_ROOT="$DATA_ROOT/cache/official_author_reid_operational_full_e2e_$DATE_TAG"
STATUS="$DATA_ROOT/logs/official_author_reid_operational_full_e2e_$DATE_TAG.status"
LOG="$DATA_ROOT/logs/official_author_reid_operational_full_e2e_$DATE_TAG.log"
PID_FILE="$DATA_ROOT/logs/official_author_reid_operational_full_e2e_$DATE_TAG.pid"
YOLACT_SELECTION="${SBEA_YOLACT_SELECTION_REPORT:-$DATA_ROOT/outputs/experiments/yolact_selection_recovered_20260720/selection_report.json}"
VISTR_SELECTION="$DATA_ROOT/outputs/experiments/vistr_faithful_coco_r101_30e_20260719/checkpoint_selection/selection_report.json"
DLC_ROOT="$DATA_ROOT/outputs/experiments/dlc_camera_holdout_cuda_repair_after_reid_20260719"
ABLATION_REPORT="$DATA_ROOT/outputs/ablations/rec11_vistr_dlc_2x2_repaired_20260720/four_way_reconstruction_report.json"
AUTHOR_SOURCE="$DATA_ROOT/models/official/fig3/id_50cm/reidmodel-body-test20220803-multi-True-effnet.pt"
AUTHOR_DEPLOYMENT="$DATA_ROOT/models/backbones/recovered_20260720/reid_author_50cm_teacher.recovered-20260720.pt"
AUTHOR_EVALUATION="$DATA_ROOT/outputs/diagnostics/reid_teacher_consistent_valid_eval_20260720/evaluation_summary.json"
AUTHOR_REPORT_ROOT="$DATA_ROOT/outputs/baselines/reid_author_50cm_operational_20260720"
AUTHOR_REPORT="$AUTHOR_REPORT_ROOT/author_reid_operational_report.json"
MONITOR_ROOT="$OUTPUT_ROOT/monitoring"
MONITOR_STOP="$MONITOR_ROOT/resource_monitor.stop"
MONITOR_STATUS="$MONITOR_ROOT/resource_monitor.status"
MONITOR_PID=""

# TensorFlow 2.10恢复DLC图时需要Conda和PyTorch目录中的CUDA 11运行库。
ENV_PREFIX="$(dirname "$(dirname "$PYTHON")")"
PYTHON_ABI="$("$PYTHON" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
export LD_LIBRARY_PATH="$ENV_PREFIX/lib:$ENV_PREFIX/lib/python$PYTHON_ABI/site-packages/torch/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export TF_FORCE_GPU_ALLOW_GROWTH=true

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
trap 'exit 143' TERM
trap 'exit 130' INT

cd "$REPO_ROOT"
mkdir -p "$CONFIG_ROOT" "$OUTPUT_ROOT" "$CACHE_ROOT" "$MONITOR_ROOT" \
  "$AUTHOR_REPORT_ROOT" "$(dirname "$STATUS")"
rm -f "$STATUS"
printf '%s\n' "$$" > "$PID_FILE.tmp"
mv "$PID_FILE.tmp" "$PID_FILE"
printf 'author_reid_operational_e2e_wait_started=%s upstream=%s\n' \
  "$(date --iso-8601=seconds)" "$UPSTREAM_STATUS" >> "$LOG"

# 四路消融会在DLC训练/选模完成后生成最终DLC checkpoint及900帧模型输入。
# 状态码可以是质量失败2，但报告必须真实执行完四组；物化器会逐项验证报告结构。
while [[ ! -s "$UPSTREAM_STATUS" ]]; do
  if [[ ! -s "$UPSTREAM_PID_FILE" ]]; then
    printf 'missing_reconstruction_ablation_pid=%s\n' "$UPSTREAM_PID_FILE" >> "$LOG"
    exit 3
  fi
  upstream_pid="$(tr -d '[:space:]' < "$UPSTREAM_PID_FILE")"
  if [[ ! "$upstream_pid" =~ ^[0-9]+$ ]] || ! kill -0 "$upstream_pid" 2>/dev/null; then
    printf 'reconstruction_ablation_disappeared_without_status=%s\n' "$upstream_pid" >> "$LOG"
    exit 3
  fi
  sleep 30
done
printf 'reconstruction_ablation_observed=%s status=%s\n' \
  "$(date --iso-8601=seconds)" "$(tr -d '[:space:]' < "$UPSTREAM_STATUS")" >> "$LOG"

for pair in \
  "yolact_selection=$YOLACT_SELECTION" \
  "vistr_selection=$VISTR_SELECTION" \
  "dlc_selection=$DLC_ROOT/selection/selection_summary.json" \
  "dlc_quality=$DLC_ROOT/quality_gate/comparison_summary.json" \
  "ablation=$ABLATION_REPORT" \
  "author_source=$AUTHOR_SOURCE" \
  "author_deployment=$AUTHOR_DEPLOYMENT" \
  "author_evaluation=$AUTHOR_EVALUATION"; do
  name="${pair%%=*}"
  path="${pair#*=}"
  if [[ ! -s "$path" ]]; then
    printf 'missing_operational_input name=%s path=%s\n' "$name" "$path" >> "$LOG"
    exit 3
  fi
done

# 每次正式运行前都重新读取并逐张量比较作者源文件和部署副本；不能仅沿用旧哈希结论。
"$PYTHON" scripts/build_author_reid_operational_report.py \
  --source-checkpoint "$AUTHOR_SOURCE" \
  --deployment-checkpoint "$AUTHOR_DEPLOYMENT" \
  --evaluation-summary "$AUTHOR_EVALUATION" \
  --output-dir "$AUTHOR_REPORT_ROOT" \
  --minimum-macro-top1 0.837034 \
  --class-names A1,A10,A2,A3,A4,A5,A6,A7,A8,A9 >> "$LOG" 2>&1 || exit $?

"$PYTHON" scripts/materialize_selected_e2e_config.py \
  --template-config "$REPO_ROOT/configs/official_full_from_initial_e2e.yaml" \
  --output-config "$CONFIG" --provenance-output "$PROVENANCE" \
  --project-name "official_author_reid_operational_full_e2e_$DATE_TAG" \
  --output-root "$OUTPUT_ROOT" --cache-root "$CACHE_ROOT" \
  --output-stem "rec11-A1A2-20220803-author-reid-operational-full-e2e" \
  --yolact-selection-report "$YOLACT_SELECTION" \
  --vistr-selection-report "$VISTR_SELECTION" \
  --dlc-selection-report "$DLC_ROOT/selection/selection_summary.json" \
  --dlc-quality-report "$DLC_ROOT/quality_gate/comparison_summary.json" \
  --reid-operational-report "$AUTHOR_REPORT" \
  --ablation-report "$ABLATION_REPORT" \
  --coca-dataset-root "$DATA_ROOT/data/official_full/extracted/SM_fig1_data/SBM-VIS-VIStR-12" \
  --device cuda:0 >> "$LOG" 2>&1 || exit $?

rm -f "$MONITOR_STOP" "$MONITOR_STATUS"
"$PYTHON" scripts/monitor_resources.py \
  --output-csv "$MONITOR_ROOT/resource_samples.csv" \
  --project-root "$OUTPUT_ROOT" --stop-file "$MONITOR_STOP" \
  --completion-status "$MONITOR_STATUS" --interval-seconds 10 >> "$LOG" 2>&1 &
MONITOR_PID=$!

/usr/bin/time -v "$PYTHON" scripts/run_pipeline.py \
  --config "$CONFIG" --device cuda:0 >> "$LOG" 2>&1
pipeline_code=$?
printf 'author_reid_operational_pipeline_finished=%s status=%s\n' \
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
  printf 'author_reid_operational_resource_monitor_failed=%s\n' "$monitor_code" >> "$LOG"
  exit "$monitor_code"
fi
"$PYTHON" scripts/summarize_resources.py \
  --input-csv "$MONITOR_ROOT/resource_samples.csv" \
  --output-dir "$MONITOR_ROOT" >> "$LOG" 2>&1 || exit $?

"$PYTHON" scripts/audit_official_full_e2e.py \
  --config "$CONFIG" --output-root "$OUTPUT_ROOT" >> "$LOG" 2>&1
audit_code=$?
printf 'author_reid_operational_final_audit_finished=%s status=%s report=%s\n' \
  "$(date --iso-8601=seconds)" "$audit_code" \
  "$OUTPUT_ROOT/FINAL_EFFECT_REPORT.json" >> "$LOG"
exit "$audit_code"

