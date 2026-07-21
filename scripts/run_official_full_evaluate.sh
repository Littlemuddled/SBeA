#!/usr/bin/env bash
set -uo pipefail

# 四类模型独立评价。只依赖对应训练产物，不被3D、身份或行为阶段失败连带阻断。
REPO_ROOT="${SBEA_CODE_ROOT:-/home/wk_workspace/code/SBeA}"
DATA_ROOT="${SBEA_DATA_ROOT:-/mnt/nas/rat_analyze/SBeA}"
CONDA_BIN="${CONDA_BIN:-/home/miniconda3/bin/conda}"
STATUS="${SBEA_EVALUATE_STATUS:-$DATA_ROOT/logs/official_full_evaluate_20260718.status}"
OUTPUT_ROOT="$DATA_ROOT/outputs/official_full_from_initial_e2e_20260718"
PREPARED="$DATA_ROOT/data/official_full/prepared"
YTVIS="$DATA_ROOT/data/official_full/extracted/SM_fig1_data/SBM-VIS-VIStR-12"
CONFIG="$REPO_ROOT/configs/official_full_from_initial_e2e.yaml"
DLC_CONFIG="$PREPARED/dlc/sbea_public_pose-sbea_public-2026-07-18/config.yaml"
EVALUATION_ROOT="$OUTPUT_ROOT/evaluation"
LOG_ROOT="$EVALUATION_ROOT/logs"
FORCE="${SBEA_EVALUATION_FORCE:-0}"
MONITOR_RESOURCES="${SBEA_EVALUATION_MONITOR_RESOURCES:-1}"
MONITOR_ROOT="${SBEA_EVALUATION_MONITOR_ROOT:-$OUTPUT_ROOT/monitoring/model_evaluation_20260718}"
RESOURCE_CSV="$MONITOR_ROOT/resource_samples.csv"
RESOURCE_STOP="$MONITOR_ROOT/resource_monitor.stop"
RESOURCE_STATUS="$MONITOR_ROOT/resource_monitor.status"
RESOURCE_LOG="$MONITOR_ROOT/resource_monitor.log"
RESOURCE_PID_FILE="$MONITOR_ROOT/resource_monitor.pid"
resource_pid=""
overall_status=1

finish_resource_monitor() {
  if [[ -z "$resource_pid" ]]; then
    return 0
  fi
  touch "$RESOURCE_STOP"
  wait "$resource_pid"
  local monitor_code=$?
  resource_pid=""
  rm -f "$RESOURCE_PID_FILE"
  if [[ "$monitor_code" != "0" ]]; then
    printf 'resource_monitor_failed status=%s log=%s\n' "$monitor_code" "$RESOURCE_LOG" >&2
    return "$monitor_code"
  fi
  if [[ ! -f "$RESOURCE_STATUS" ]] || [[ "$(<"$RESOURCE_STATUS")" != "0" ]]; then
    printf 'resource_monitor_missing_success_status=%s\n' "$RESOURCE_STATUS" >&2
    return 3
  fi
  "$CONDA_BIN" run --no-capture-output -n sbea \
    python scripts/summarize_resources.py \
    --input-csv "$RESOURCE_CSV" \
    --output-dir "$MONITOR_ROOT" >> "$RESOURCE_LOG" 2>&1
}

finish() {
  local shell_status=$?
  local final_status="$overall_status"
  finish_resource_monitor
  local monitor_status=$?
  if [[ "$monitor_status" != "0" && "$final_status" == "0" ]]; then
    final_status="$monitor_status"
  fi
  if [[ "$shell_status" != "0" && "$final_status" == "0" ]]; then
    final_status="$shell_status"
  fi
  printf '%s\n' "$final_status" > "$STATUS.tmp"
  mv "$STATUS.tmp" "$STATUS"
}
trap finish EXIT

cd "$REPO_ROOT"
mkdir -p "$EVALUATION_ROOT" "$LOG_ROOT" "$MONITOR_ROOT"

# 精确解析四个训练status，并检查评价所需模型；不读取端到端总状态。
"$CONDA_BIN" run --no-capture-output -n sbea python - "$OUTPUT_ROOT" "$DLC_CONFIG" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
dlc_config = Path(sys.argv[2])
required = {
    "yolact_model": root / "training/yolact_model/model_state.pth",
    "vistr_model": root / "training/vistr_model/checkpoint.pth",
    "reid_model": root / "training/reid_model/best_model_state.pt",
    "dlc_model": dlc_config,
}
for stage, artifact in required.items():
    status_path = root / "training" / stage / "status.json"
    if not status_path.is_file():
        raise RuntimeError(f"missing training status: {status_path}")
    status = json.loads(status_path.read_text(encoding="utf-8"))
    if status.get("success") is not True:
        raise RuntimeError(f"training stage is not successful: {stage}")
    if not artifact.is_file() or artifact.stat().st_size == 0:
        raise RuntimeError(f"missing evaluation input: {artifact}")
print("MODEL_EVALUATION_INPUTS_OK")
PY
if [[ "$?" != "0" ]]; then
  overall_status=2
  exit 2
fi

# 资源采样器只读系统状态。按本次输出根目录匹配子进程，可覆盖命令行中没有
# 代码绝对路径的ReID和DLC评价进程；绝不终止或调整服务器上的任何计算进程。
if [[ "$MONITOR_RESOURCES" == "1" ]]; then
  if [[ -f "$RESOURCE_PID_FILE" ]]; then
    old_resource_pid="$(<"$RESOURCE_PID_FILE")"
    if [[ "$old_resource_pid" =~ ^[0-9]+$ ]] && kill -0 "$old_resource_pid" 2>/dev/null; then
      printf 'resource_monitor_already_running pid=%s file=%s\n' \
        "$old_resource_pid" "$RESOURCE_PID_FILE" >&2
      overall_status=4
      exit 4
    fi
  fi
  rm -f "$RESOURCE_STOP" "$RESOURCE_STATUS" "$RESOURCE_PID_FILE"
  "$CONDA_BIN" run --no-capture-output -n sbea \
    python scripts/monitor_resources.py \
    --output-csv "$RESOURCE_CSV" \
    --project-root "$OUTPUT_ROOT" \
    --stop-file "$RESOURCE_STOP" \
    --completion-status "$RESOURCE_STATUS" \
    --interval-seconds 10 > "$RESOURCE_LOG" 2>&1 &
  resource_pid=$!
  printf '%s\n' "$resource_pid" > "$RESOURCE_PID_FILE.tmp"
  mv "$RESOURCE_PID_FILE.tmp" "$RESOURCE_PID_FILE"
  printf 'resource_monitor_started pid=%s csv=%s\n' "$resource_pid" "$RESOURCE_CSV"
fi

run_evaluation() {
  local name="$1"
  shift
  local directory="$EVALUATION_ROOT/$name"
  local log="$LOG_ROOT/$name.log"
  local status="$LOG_ROOT/$name.status"
  if [[ "$FORCE" != "1" ]] && "$CONDA_BIN" run --no-capture-output -n sbea \
      python scripts/audit_model_evaluations.py \
      --output-root "$OUTPUT_ROOT" --required "$name" --check-only \
      > /dev/null 2>&1; then
    printf 'resume: validated independent evaluation %s\n' "$name"
    printf '0\n' > "$status.tmp"
    mv "$status.tmp" "$status"
    return 0
  fi
  printf 'evaluation_started name=%s time=%s log=%s\n' \
    "$name" "$(date --iso-8601=seconds)" "$log"
  mkdir -p "$directory"
  /usr/bin/time -v "$@" > "$log" 2>&1
  local code=$?
  printf '%s\n' "$code" > "$status.tmp"
  mv "$status.tmp" "$status"
  if [[ "$code" != "0" ]]; then
    printf 'evaluation_failed name=%s status=%s log=%s\n' "$name" "$code" "$log" >&2
    return "$code"
  fi
  "$CONDA_BIN" run --no-capture-output -n sbea \
    python scripts/audit_model_evaluations.py \
    --output-root "$OUTPUT_ROOT" --required "$name" --check-only \
    >> "$log" 2>&1
  code=$?
  if [[ "$code" != "0" ]]; then
    printf '%s\n' "$code" > "$status.tmp"
    mv "$status.tmp" "$status"
    printf 'evaluation_validation_failed name=%s status=%s log=%s\n' \
      "$name" "$code" "$log" >&2
    return "$code"
  fi
  printf 'evaluation_finished name=%s time=%s\n' "$name" "$(date --iso-8601=seconds)"
  return 0
}

printf 'independent_evaluation_started=%s\n' "$(date --iso-8601=seconds)"
overall_status=0
for split in valid test; do
  run_evaluation "yolact_$split" "$CONDA_BIN" run --no-capture-output -n sbea \
    python scripts/evaluate_yolact_dataset.py \
    --repo "$REPO_ROOT" \
    --checkpoint "$OUTPUT_ROOT/training/yolact_model/model_state.pth" \
    --image-root "$PREPARED/segmentation/$split/JPEGImages" \
    --annotation "$PREPARED/segmentation/coco_annotations/instances_${split}.json" \
    --output-root "$OUTPUT_ROOT/evaluation/yolact_$split" \
    --device cuda:0 \
    --threshold 0.01 \
    --batch-size 8 \
    --montage-count 12 || overall_status=1
done

for split in valid test; do
  run_evaluation "vistr_$split" "$CONDA_BIN" run --no-capture-output -n sbea \
    python scripts/evaluate_vistr_dataset.py \
    --repo "$REPO_ROOT" \
    --checkpoint "$OUTPUT_ROOT/training/vistr_model/checkpoint.pth" \
    --dataset-root "$YTVIS" \
    --split "$split" \
    --output-root "$OUTPUT_ROOT/evaluation/vistr_$split" \
    --device cuda:0 || overall_status=1
done

run_evaluation reid_cross_session "$CONDA_BIN" run --no-capture-output -n sbea \
  python scripts/evaluate_reid_manifest.py \
  --checkpoint "$OUTPUT_ROOT/training/reid_model/best_model_state.pt" \
  --manifest "$OUTPUT_ROOT/training/reid_manifest/manifest.csv" \
  --output-root "$OUTPUT_ROOT/evaluation/reid_cross_session" \
  --device cuda:0 \
  --batch-size 64 \
  --workers 8 || overall_status=1

# 全部公开姿态 crop 都参与 DLC 官方评价；可视化只抽样，避免写一万多张重复 PNG。
run_evaluation dlc_public_pose "$CONDA_BIN" run --no-capture-output -n sbea \
  python scripts/evaluate_dlc_project.py \
  --config "$DLC_CONFIG" \
  --output-root "$OUTPUT_ROOT/evaluation/dlc_public_pose" \
  --gpu 0 || overall_status=1

if [[ "$overall_status" != "0" ]]; then
  printf 'independent_evaluation_has_failures=%s\n' "$overall_status" >&2
  exit "$overall_status"
fi
"$CONDA_BIN" run --no-capture-output -n sbea \
  python scripts/audit_model_evaluations.py --output-root "$OUTPUT_ROOT"
printf 'independent_evaluation_finished=%s\n' "$(date --iso-8601=seconds)"
