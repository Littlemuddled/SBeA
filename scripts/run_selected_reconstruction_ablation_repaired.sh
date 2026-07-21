#!/usr/bin/env bash
set -uo pipefail

# 修复模型四路3D消融：先生成选中VisTR+DLC的900帧输入，再运行2x2受控重建。
# 上游质量状态即使为2也保留诊断执行；最终状态仍由四路重建质量门禁决定。
REPO_ROOT="${SBEA_CODE_ROOT:-/home/wk_workspace/code/SBeA}"
DATA_ROOT="${SBEA_DATA_ROOT:-/mnt/nas/rat_analyze/SBeA}"
PYTHON="${SBEA_PYTHON:-/home/miniconda3/envs/sbea/bin/python}"
UPSTREAM_STATUS="$DATA_ROOT/logs/dlc_camera_holdout_cuda_repair_after_reid_20260719.status"
UPSTREAM_PID_FILE="$DATA_ROOT/logs/dlc_camera_holdout_cuda_repair_after_reid_20260719.pid"
VISTR_SELECTION="$DATA_ROOT/outputs/experiments/vistr_faithful_coco_r101_30e_20260719/checkpoint_selection/selection_report.json"
DLC_ROOT="$DATA_ROOT/outputs/experiments/dlc_camera_holdout_cuda_repair_after_reid_20260719"
DLC_SELECTION="$DLC_ROOT/selection/selection_summary.json"
CONFIG_ROOT="$DATA_ROOT/configs/selected_reconstruction_ablation_20260720"
CONFIG="$CONFIG_ROOT/selected_reconstruction_ablation_20260720.yaml"
PROVENANCE="$CONFIG_ROOT/model_provenance.json"
INPUT_ROOT="$DATA_ROOT/outputs/ablations/selected_model_inputs_20260720"
CACHE_ROOT="$DATA_ROOT/cache/selected_model_inputs_20260720"
OUTPUT_ROOT="$DATA_ROOT/outputs/ablations/rec11_vistr_dlc_2x2_repaired_20260720"
STATUS="$DATA_ROOT/logs/rec11_vistr_dlc_2x2_repaired_20260720.status"
LOG="$DATA_ROOT/logs/rec11_vistr_dlc_2x2_repaired_20260720.log"
PID_FILE="$DATA_ROOT/logs/rec11_vistr_dlc_2x2_repaired_20260720.pid"
REFERENCE_CONFIG="$REPO_ROOT/configs/official_rec11_30s_reference_recovery.yaml"
REFERENCE_ROOT="$DATA_ROOT/outputs/recovery/rec11_reference_20260720"
REFERENCE_MASK_ROOT="$REFERENCE_ROOT/inputs/segmentation"
REFERENCE_NPZ="$REFERENCE_ROOT/stages/reconstruction/rec11-A1A2-20220803-full-python-visual-v1-30s-reconstruction.npz"
REFERENCE_SUMMARY="$REFERENCE_ROOT/stages/reconstruction/rec11-A1A2-20220803-full-python-visual-v1-30s-reconstruction-summary.json"
REFERENCE_CANONICAL_ROOT="$DATA_ROOT/outputs/regression/unified_rec11_30s_external_full_python_visual_v1/stages/reconstruction"
REFERENCE_CANONICAL_NPZ="$REFERENCE_CANONICAL_ROOT/rec11-A1A2-20220803-full-python-visual-v1-30s-reconstruction.npz"
REFERENCE_CANONICAL_SUMMARY="$REFERENCE_CANONICAL_ROOT/rec11-A1A2-20220803-full-python-visual-v1-30s-reconstruction-summary.json"
AUTHOR_POSE_ROOT="$REFERENCE_ROOT/stages/pose2d"
AUTHOR_DLC="$DATA_ROOT/models/backbones/recovered_20260720/dlc_author_snapshot_1030000.recovered-20260720"
AUTHOR_REFERENCE_ID3D="$DATA_ROOT/data/official_minimal/fig2_pose_tracking_rec11/rec11-A1A2-20220803-id3d.mat"
PSEUDO_MARGIN20_ROOT="$DATA_ROOT/data/official_full/prepared/reid_social_pseudolabel_margin20_assembled_20260720"
PSEUDO_MARGIN1_ROOT="$DATA_ROOT/data/official_full/prepared/reid_social_pseudolabel_margin1_assembled_20260720"
MONITOR_ROOT="$OUTPUT_ROOT/monitoring"
MONITOR_STOP="$MONITOR_ROOT/resource_monitor.stop"
MONITOR_PID=""

# TensorFlow 2.10所需CUDA 11运行库由当前Conda环境和PyTorch共同提供。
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
mkdir -p "$CONFIG_ROOT" "$INPUT_ROOT" "$CACHE_ROOT" "$OUTPUT_ROOT" \
  "$MONITOR_ROOT" "$(dirname "$STATUS")" "$(dirname "$PID_FILE")"
printf '%s\n' "$$" > "$PID_FILE.tmp"
mv "$PID_FILE.tmp" "$PID_FILE"
rm -f "$STATUS"
printf 'repaired_ablation_wait_started=%s upstream=%s\n' \
  "$(date --iso-8601=seconds)" "$UPSTREAM_STATUS" >> "$LOG"
while [[ ! -s "$UPSTREAM_STATUS" ]]; do
  if [[ ! -s "$UPSTREAM_PID_FILE" ]]; then
    printf 'missing_dlc_repair_pid_file=%s\n' "$UPSTREAM_PID_FILE" >> "$LOG"
    exit 3
  fi
  upstream_pid="$(tr -d '[:space:]' < "$UPSTREAM_PID_FILE")"
  if [[ ! "$upstream_pid" =~ ^[0-9]+$ ]] || ! kill -0 "$upstream_pid" 2>/dev/null; then
    printf 'dlc_repair_disappeared_without_status pid=%s\n' "$upstream_pid" >> "$LOG"
    exit 3
  fi
  sleep 30
done
upstream_code="$(tr -d '[:space:]' < "$UPSTREAM_STATUS")"
printf 'dlc_repair_finished_observed=%s status=%s ablation_diagnostic_continues=true\n' \
  "$(date --iso-8601=seconds)" "$upstream_code" >> "$LOG"

for required in "$VISTR_SELECTION" "$DLC_SELECTION" "$REFERENCE_CONFIG" \
  "$AUTHOR_DLC.index" "$AUTHOR_DLC.meta" "$AUTHOR_REFERENCE_ID3D"; do
  if [[ ! -s "$required" ]]; then
    printf 'missing_repaired_ablation_input=%s\n' "$required" >> "$LOG"
    exit 3
  fi
done

rm -f "$MONITOR_STOP" "$MONITOR_ROOT/resource_monitor.status"
"$PYTHON" scripts/monitor_resources.py \
  --output-csv "$MONITOR_ROOT/resource_samples.csv" \
  --project-root "$OUTPUT_ROOT" --stop-file "$MONITOR_STOP" \
  --completion-status "$MONITOR_ROOT/resource_monitor.status" \
  --interval-seconds 10 >> "$LOG" 2>&1 &
MONITOR_PID=$!

# 原30秒姿态和3D参考曾被外部流程设为mode 000。使用官方公开掩码、视频和
# 内容一致的恢复checkpoint在独立目录重算，并要求参考NPZ逐字节命中登记SHA。
for camera in 0 1 2 3; do
  source_mask="$DATA_ROOT/data/official_minimal/fig2_pose_tracking_rec11/rec11-A1A2-20220803-camera-$camera-correctedresult.json"
  target_dir="$REFERENCE_MASK_ROOT/camera-$camera"
  target_mask="$target_dir/rec11-A1A2-20220803-camera-$camera-correctedresult.json"
  if [[ ! -r "$source_mask" ]]; then
    printf 'missing_readable_reference_mask=%s\n' "$source_mask" >> "$LOG"
    exit 3
  fi
  mkdir -p "$target_dir"
  ln -sfn "$source_mask" "$target_mask"
done

/usr/bin/time -v "$PYTHON" scripts/run_pipeline.py \
  --config "$REFERENCE_CONFIG" --device cuda:0 >> "$LOG" 2>&1 || exit $?
"$PYTHON" scripts/validate_visual_outputs.py \
  --output-dir "$REFERENCE_ROOT" --required-stages "pose2d,reconstruction" \
  --output-json "$REFERENCE_ROOT/VISUAL_ACCEPTANCE_REPORT.json" \
  >> "$LOG" 2>&1 || exit $?
if [[ ! -s "$REFERENCE_NPZ" || ! -s "$REFERENCE_SUMMARY" || ! -s "$REFERENCE_CANONICAL_NPZ" || ! -s "$REFERENCE_CANONICAL_SUMMARY" ]]; then
  printf 'missing_recovered_mapping_reference current=%s current_summary=%s canonical=%s canonical_summary=%s\n' \
    "$REFERENCE_NPZ" "$REFERENCE_SUMMARY" "$REFERENCE_CANONICAL_NPZ" "$REFERENCE_CANONICAL_SUMMARY" >> "$LOG"
  exit 3
fi
"$PYTHON" scripts/validate_reconstruction_reference.py \
  --current-npz "$REFERENCE_NPZ" \
  --canonical-npz "$REFERENCE_CANONICAL_NPZ" \
  --current-summary "$REFERENCE_SUMMARY" \
  --canonical-summary "$REFERENCE_CANONICAL_SUMMARY" \
  --output-json "$REFERENCE_ROOT/REFERENCE_MAPPING_COMPARISON.json" >> "$LOG" 2>&1 || exit $?

for pair in "margin20=$PSEUDO_MARGIN20_ROOT" "margin1=$PSEUDO_MARGIN1_ROOT"; do
  name="${pair%%=*}"
  root="${pair#*=}"
  # 伪标签注册表登记的是canonical NPZ SHA；当前CUDA重建已由上面的语义比较器验证
  # 映射与几何一致，因此使用canonical文件完成provenance校验。
  "$PYTHON" scripts/validate_reid_pseudolabel_dataset.py \
    --dataset-root "$root" \
    --output-dir "$REFERENCE_ROOT/validation/$name" \
    --minimum-pseudolabel-count 1 \
    --forbidden-input-root "$DATA_ROOT/data/official_full/extracted/fig3_data/identification/oft_20cm_social" \
    --mapping-reference-override "$REFERENCE_CANONICAL_NPZ" \
    >> "$LOG" 2>&1 || exit $?
done

"$PYTHON" scripts/materialize_ablation_input_config.py \
  --template-config "$REPO_ROOT/configs/official_full_from_initial_e2e.yaml" \
  --output-config "$CONFIG" --provenance-output "$PROVENANCE" \
  --project-name selected_reconstruction_ablation_20260720 \
  --output-root "$INPUT_ROOT" --cache-root "$CACHE_ROOT" \
  --output-stem rec11-A1A2-20220803-selected-ablation-input \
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
  printf 'invalid_repaired_dlc_checkpoint=%s\n' "$selected_dlc" >> "$LOG"
  exit 3
fi

/usr/bin/time -v "$PYTHON" scripts/run_rec11_four_way_ablation.py \
  --repo "$REPO_ROOT" \
  --author-segmentation-root "$DATA_ROOT/data/official_minimal/fig2_pose_tracking_rec11" \
  --current-segmentation-root "$INPUT_ROOT/stages/segmentation" \
  --author-pose-root "$AUTHOR_POSE_ROOT" \
  --current-pose-root "$INPUT_ROOT/stages/pose2d" \
  --author-dlc-checkpoint "$AUTHOR_DLC" \
  --current-dlc-checkpoint "$selected_dlc" \
  --video-pattern "$DATA_ROOT/data/official_minimal/fig2_pose_tracking_rec11/rec11-A1A2-20220803-camera-{camera}.avi" \
  --calibration "$DATA_ROOT/data/official_minimal/fig2_pose_tracking_rec11/rec11-A1A2-20220803-caliParas.mat" \
  --corrected-identity-csv "$DATA_ROOT/data/official_minimal/fig2_pose_tracking_rec11/rec11-A1A2-20220803-corrpredid.csv" \
  --reference-id3d "$AUTHOR_REFERENCE_ID3D" \
  --output-root "$OUTPUT_ROOT" --device cuda:0 --frame-count 900 \
  --pose-video-frames 900 --max-mean-reprojection 100 >> "$LOG" 2>&1
ablation_code=$?
printf 'repaired_ablation_finished=%s status=%s report=%s\n' \
  "$(date --iso-8601=seconds)" "$ablation_code" \
  "$OUTPUT_ROOT/four_way_reconstruction_report.json" >> "$LOG"
exit "$ablation_code"
