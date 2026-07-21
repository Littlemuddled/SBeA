#!/usr/bin/env bash
set -uo pipefail

# 公开DLC完整长训：只使用相机1--3训练/内部选模，完整相机4只在选模结束后评价一次。
# 任务等待ReID链释放GPU；上游质量门禁即使返回2，本任务仍按独立协议继续并保留该状态。
REPO_ROOT="${SBEA_CODE_ROOT:-/home/wk_workspace/code/SBeA}"
DATA_ROOT="${SBEA_DATA_ROOT:-/mnt/nas/rat_analyze/SBeA}"
PYTHON="${SBEA_PYTHON:-/home/miniconda3/envs/sbea/bin/python}"

# TensorFlow 2.10按CUDA 11.2构建，而本环境的CUDA运行库分别由Conda和PyTorch提供。
# 这里仅为本任务补充动态库搜索路径，不修改系统库，也不污染其他服务器进程。
ENV_PREFIX="$(dirname "$(dirname "$PYTHON")")"
PYTHON_ABI="$("$PYTHON" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
TORCH_LIBRARY_DIR="$ENV_PREFIX/lib/python$PYTHON_ABI/site-packages/torch/lib"
export LD_LIBRARY_PATH="$ENV_PREFIX/lib:$TORCH_LIBRARY_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export TF_FORCE_GPU_ALLOW_GROWTH=true

UPSTREAM_STATUS="${SBEA_REID_STATUS:-$DATA_ROOT/logs/reid_imagenet_protocols_20260718.status}"
UPSTREAM_PID_FILE="${SBEA_REID_PID_FILE:-$DATA_ROOT/logs/reid_imagenet_protocols_20260718.pid}"
PROJECT_ROOT="${SBEA_DLC_PROJECT_ROOT:-$DATA_ROOT/data/official_full/prepared/dlc_camera_holdout_cam123_to_cam4_20260719}"
CONFIG="$PROJECT_ROOT/config.yaml"
SOURCE_PROJECT="${SBEA_DLC_SOURCE_PROJECT:-$DATA_ROOT/data/official_full/prepared/dlc/sbea_public_pose-sbea_public-2026-07-18}"
HOLDOUT_H5="$SOURCE_PROJECT/labeled-data/valid_seg-1-mouse-day1-camera-4/CollectedData_sbea_public.h5"
AUTHOR_PRIMARY="$DATA_ROOT/models/official/fig2/dlc/snapshot-1030000"
AUTHOR_RECOVERED="$DATA_ROOT/models/backbones/recovered_20260720/dlc_author_snapshot_1030000.recovered-20260720"
if [[ -n "${SBEA_DLC_AUTHOR_CHECKPOINT:-}" ]]; then
  AUTHOR="$SBEA_DLC_AUTHOR_CHECKPOINT"
elif [[ -r "$AUTHOR_RECOVERED.index" && -r "$AUTHOR_RECOVERED.meta" \
        && -r "$AUTHOR_RECOVERED.data-00000-of-00001" ]]; then
  AUTHOR="$AUTHOR_RECOVERED"
else
  AUTHOR="$AUTHOR_PRIMARY"
fi
# 允许修复实验使用独立目录，避免覆盖首次CUDA启动失败的日志和状态证据。
OUTPUT_ROOT="${SBEA_DLC_OUTPUT_ROOT:-$DATA_ROOT/outputs/experiments/dlc_camera_holdout_cam123_to_cam4_20260719}"
STATUS="${SBEA_DLC_STATUS:-$DATA_ROOT/logs/dlc_camera_holdout_full_20260719.status}"
LOG="${SBEA_DLC_LOG:-$DATA_ROOT/logs/dlc_camera_holdout_full_20260719.log}"
MONITOR_ROOT="$OUTPUT_ROOT/monitoring"
MONITOR_STOP="$MONITOR_ROOT/resource_monitor.stop"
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
    if [[ "$monitor_code" == "0" ]]; then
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
mkdir -p "$OUTPUT_ROOT" "$MONITOR_ROOT" "$(dirname "$STATUS")"
rm -f "$STATUS"
printf 'dlc_holdout_wait_started=%s upstream=%s\n' \
  "$(date --iso-8601=seconds)" "$UPSTREAM_STATUS" >> "$LOG"
while [[ ! -s "$UPSTREAM_STATUS" ]]; do
  if [[ ! -s "$UPSTREAM_PID_FILE" ]]; then
    printf 'missing_reid_pid_file=%s\n' "$UPSTREAM_PID_FILE" >> "$LOG"
    exit 3
  fi
  upstream_pid="$(tr -d '[:space:]' < "$UPSTREAM_PID_FILE")"
  if [[ ! "$upstream_pid" =~ ^[0-9]+$ ]] || ! kill -0 "$upstream_pid" 2>/dev/null; then
    printf 'reid_process_disappeared_without_status pid=%s\n' "$upstream_pid" >> "$LOG"
    exit 3
  fi
  sleep 30
done
upstream_code="$(tr -d '[:space:]' < "$UPSTREAM_STATUS")"
printf 'reid_finished_observed=%s status=%s dlc_independent_continues=true\n' \
  "$(date --iso-8601=seconds)" "$upstream_code" >> "$LOG"

for required in "$CONFIG" "$HOLDOUT_H5" "$AUTHOR.index" "$AUTHOR.meta"; do
  if [[ ! -s "$required" ]]; then
    printf 'missing_dlc_input=%s\n' "$required" >> "$LOG"
    exit 3
  fi
done
if ! compgen -G "$AUTHOR.data-*" >/dev/null; then
  printf 'missing_dlc_author_data_prefix=%s\n' "$AUTHOR" >> "$LOG"
  exit 3
fi
for pair in \
  ".index=320a9ab9264980558daa42010c3acb5c12543cf73e2a2c5f7815dea341034bd1" \
  ".meta=248ed9399cf1bd505ebb8cf7bc9c98489fa8e4c57079c41d90853db654f91065" \
  ".data-00000-of-00001=32b445289e198736ddb6bed3180c2b75ecd631e9457d6406fa99244d19ad71b9"; do
  suffix="${pair%%=*}"
  expected="${pair#*=}"
  actual="$(sha256sum "$AUTHOR$suffix" | awk '{print $1}')"
  if [[ "$actual" != "$expected" ]]; then
    printf 'dlc_author_sha256_mismatch suffix=%s actual=%s\n' \
      "$suffix" "$actual" >> "$LOG"
    exit 3
  fi
done

for library_dir in "$ENV_PREFIX/lib" "$TORCH_LIBRARY_DIR"; do
  if [[ ! -d "$library_dir" ]]; then
    printf 'missing_tensorflow_library_dir=%s\n' "$library_dir" >> "$LOG"
    exit 3
  fi
done

# 长训前必须确认TensorFlow真实看见GPU。仅成功导入TensorFlow不等于CUDA后端可用。
printf 'tensorflow_gpu_preflight_started=%s ld_library_path=%s\n' \
  "$(date --iso-8601=seconds)" "$LD_LIBRARY_PATH" >> "$LOG"
"$PYTHON" - <<'PY' >> "$LOG" 2>&1
import json

import tensorflow as tf

devices = tf.config.list_physical_devices("GPU")
print(
    json.dumps(
        {
            "tensorflow_version": tf.__version__,
            "build_info": tf.sysconfig.get_build_info(),
            "gpu_devices": [device.name for device in devices],
        },
        ensure_ascii=True,
        default=str,
        sort_keys=True,
    )
)
if not devices:
    raise RuntimeError("TensorFlow GPU preflight failed: no GPU device is visible")
PY
tensorflow_preflight_code=$?
if [[ "$tensorflow_preflight_code" != "0" ]]; then
  printf 'tensorflow_gpu_preflight_failed=%s\n' "$tensorflow_preflight_code" >> "$LOG"
  exit "$tensorflow_preflight_code"
fi
printf 'tensorflow_gpu_preflight_passed=%s\n' "$(date --iso-8601=seconds)" >> "$LOG"

rm -f "$MONITOR_STOP" "$MONITOR_ROOT/resource_monitor.status"
# train_dlc命令行携带DLC工程路径而非实验输出路径，用它才能正确归属PID和RSS。
"$PYTHON" scripts/monitor_resources.py \
  --output-csv "$MONITOR_ROOT/resource_samples.csv" \
  --project-root "$PROJECT_ROOT" \
  --stop-file "$MONITOR_STOP" \
  --completion-status "$MONITOR_ROOT/resource_monitor.status" \
  --interval-seconds 10 >> "$LOG" 2>&1 &
MONITOR_PID=$!

training_complete=1
if [[ -s "$PROJECT_ROOT/sbea_dlc_training_summary.json" ]]; then
  "$PYTHON" - "$PROJECT_ROOT/sbea_dlc_training_summary.json" <<'PY'
import json, re, sys
from pathlib import Path
s = json.loads(Path(sys.argv[1]).read_text())
match = re.search(r"snapshot-(\d+)$", str(s.get("latest_snapshot", "")))
ok = (
    s.get("success") is True
    and int(s.get("max_iterations", -1)) == 1030000
    and match is not None
    and int(match.group(1)) >= 1030000
)
raise SystemExit(0 if ok else 1)
PY
  training_complete=$?
fi

if [[ "$training_complete" != "0" ]]; then
  pose_cfg=("$PROJECT_ROOT"/dlc-models/iteration-*/*/train/pose_cfg.yaml)
  if [[ "${#pose_cfg[@]}" != "1" || ! -s "${pose_cfg[0]}" ]]; then
    printf 'expected_one_pose_cfg found=%s\n' "${#pose_cfg[@]}" >> "$LOG"
    exit 3
  fi
  snapshot_indices=("${pose_cfg[0]%/pose_cfg.yaml}"/snapshot-*.index)
  mode=(--default-backbone-initialization)
  if [[ -e "${snapshot_indices[0]}" ]]; then
    latest_index="$(printf '%s\n' "${snapshot_indices[@]}" | sort -V | tail -n 1)"
    latest_prefix="${latest_index%.index}"
    mode=(--resume-checkpoint-prefix "$latest_prefix")
    printf 'dlc_resume_checkpoint=%s\n' "$latest_prefix" >> "$LOG"
  else
    printf 'dlc_initialization=verified_resnet50_default\n' >> "$LOG"
  fi
  /usr/bin/time -v "$PYTHON" scripts/train_dlc.py \
    --config "$CONFIG" "${mode[@]}" \
    --shuffle 1 --training-set-index 0 --max-iterations 1030000 \
    --display-iterations 1000 --save-iterations 50000 --gpu 0 \
    >> "$OUTPUT_ROOT/training.log" 2>&1
  train_code=$?
  if [[ "$train_code" != "0" ]]; then
    printf 'dlc_training_failed=%s\n' "$train_code" >> "$LOG"
    exit "$train_code"
  fi
else
  printf 'resume: validated completed DLC 1030000-step training\n' >> "$LOG"
fi

# 只在训练相机内部10%验证集上评价所有快照并选模。
prepare_clean_dlc_evaluation_cache() {
  # DLC 2.2会扫描工程根目录下所有evaluation-results*目录并合并旧CSV。
  # 训练快照被隔离或重新生成时，旧目录会把已不存在的iteration重新带回汇总表，
  # 因此每次正式评价前将历史缓存改名到不匹配的quarantine前缀，并保留全部证据。
  local cache_path cache_name quarantine_path stamp
  stamp="$(date +%Y%m%d_%H%M%S)"
  shopt -s nullglob
  for cache_path in "$PROJECT_ROOT"/evaluation-results*; do
    [[ -d "$cache_path" ]] || continue
    cache_name="$(basename "$cache_path")"
    quarantine_path="$PROJECT_ROOT/quarantine_${cache_name}_${stamp}"
    mv "$cache_path" "$quarantine_path"
    printf 'quarantined_dlc_evaluation_cache=%s destination=%s\n' \
      "$cache_path" "$quarantine_path" >> "$LOG"
  done
  shopt -u nullglob
}

prepare_clean_dlc_evaluation_cache
"$PYTHON" scripts/set_dlc_snapshot_index.py --config "$CONFIG" --snapshot-index all \
  >> "$LOG" 2>&1 || exit $?
mkdir -p "$OUTPUT_ROOT/internal_validation"
"$PYTHON" scripts/evaluate_dlc_project.py \
  --config "$CONFIG" --output-root "$OUTPUT_ROOT/internal_validation" \
  --shuffle 1 --training-set-index 0 --gpu 0 \
  >> "$OUTPUT_ROOT/internal_validation.log" 2>&1 || exit $?
mkdir -p "$OUTPUT_ROOT/selection"
"$PYTHON" scripts/select_dlc_checkpoint.py \
  --evaluation-summary "$OUTPUT_ROOT/internal_validation/evaluation_summary.json" \
  --config "$CONFIG" --output-root "$OUTPUT_ROOT/selection" \
  --metric 'Test error(px)' --update-config >> "$LOG" 2>&1 || exit $?
selected="$(tr -d '\r\n' < "$OUTPUT_ROOT/selection/selected_checkpoint_prefix.txt")"
if [[ -z "$selected" || ! -s "$selected.index" || ! -s "$selected.meta" ]]; then
  printf 'invalid_selected_dlc_checkpoint=%s\n' "$selected" >> "$LOG"
  exit 3
fi

# 外部相机4在选模后只评价一次；作者checkpoint走完全相同的代码和标签。
mkdir -p "$OUTPUT_ROOT/candidate_holdout" "$OUTPUT_ROOT/author_holdout"
"$PYTHON" scripts/evaluate_dlc_camera_holdout.py \
  --checkpoint-prefix "$selected" --label-h5 "$HOLDOUT_H5" \
  --source-project-root "$SOURCE_PROJECT" --output-root "$OUTPUT_ROOT/candidate_holdout" \
  --gpu 0 --crop-size 320 --locref-stdev 7.2801 --pcutoff 0.6 \
  >> "$OUTPUT_ROOT/candidate_holdout.log" 2>&1 || exit $?
"$PYTHON" scripts/evaluate_dlc_camera_holdout.py \
  --checkpoint-prefix "$AUTHOR" --label-h5 "$HOLDOUT_H5" \
  --source-project-root "$SOURCE_PROJECT" --output-root "$OUTPUT_ROOT/author_holdout" \
  --gpu 0 --crop-size 320 --locref-stdev 7.2801 --pcutoff 0.6 \
  >> "$OUTPUT_ROOT/author_holdout.log" 2>&1 || exit $?
mkdir -p "$OUTPUT_ROOT/quality_gate"
"$PYTHON" scripts/compare_dlc_camera_holdout.py \
  --candidate-summary "$OUTPUT_ROOT/candidate_holdout/evaluation_summary.json" \
  --author-summary "$OUTPUT_ROOT/author_holdout/evaluation_summary.json" \
  --output-root "$OUTPUT_ROOT/quality_gate" \
  --maximum-candidate-to-author-ratio 1.0 --paper-reference-error-px 7.44 \
  >> "$LOG" 2>&1
quality_code=$?
printf 'dlc_holdout_full_finished=%s status=%s selected=%s\n' \
  "$(date --iso-8601=seconds)" "$quality_code" "$selected" >> "$LOG"
exit "$quality_code"
