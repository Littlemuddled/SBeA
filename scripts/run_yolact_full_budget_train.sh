#!/usr/bin/env bash
set -uo pipefail

# 公开全量YOLACT长预算训练。只处理训练与资源监控；valid逐checkpoint选模由后续独立
# 评价任务完成，避免test参与训练决策。默认输出全部位于NAS并支持last checkpoint恢复。
REPO_ROOT="${SBEA_CODE_ROOT:-/home/wk_workspace/code/SBeA}"
DATA_ROOT="${SBEA_DATA_ROOT:-/mnt/nas/rat_analyze/SBeA}"
CONDA_PYTHON="${SBEA_PYTHON:-/home/miniconda3/envs/sbea/bin/python}"
OUTPUT_ROOT="${SBEA_YOLACT_OUTPUT_ROOT:-$DATA_ROOT/outputs/experiments/yolact_full_100k_20260718}"
DATASET_ROOT="${SBEA_YOLACT_DATASET_ROOT:-$DATA_ROOT/data/official_full/prepared/segmentation}"
BACKBONE="${SBEA_YOLACT_BACKBONE:-$DATA_ROOT/models/backbones/resnet50-19c8e357.pth}"
TARGET_ITERATIONS="${SBEA_YOLACT_TARGET_ITERATIONS:-100000}"
SAVE_INTERVAL="${SBEA_YOLACT_SAVE_INTERVAL:-10000}"
STATUS="${SBEA_YOLACT_STATUS:-$DATA_ROOT/logs/yolact_full_100k_20260718.status}"
TRAIN_LOG="${SBEA_YOLACT_TRAIN_LOG:-$DATA_ROOT/logs/yolact_full_100k_20260718.train.log}"
MONITOR_ROOT="$OUTPUT_ROOT/monitoring"
RESOURCE_CSV="$MONITOR_ROOT/resource_samples.csv"
RESOURCE_STOP="$MONITOR_ROOT/resource_monitor.stop"
RESOURCE_STATUS="$MONITOR_ROOT/resource_monitor.status"
RESOURCE_LOG="$MONITOR_ROOT/resource_monitor.log"
RESOURCE_PID_FILE="$MONITOR_ROOT/resource_monitor.pid"
resource_pid=""

finish() {
  local shell_status=$?
  local final_status="$shell_status"
  if [[ -n "$resource_pid" ]]; then
    touch "$RESOURCE_STOP"
    wait "$resource_pid"
    local monitor_code=$?
    resource_pid=""
    rm -f "$RESOURCE_PID_FILE"
    if [[ "$monitor_code" != "0" && "$final_status" == "0" ]]; then
      final_status="$monitor_code"
    fi
    if [[ "$monitor_code" == "0" ]]; then
      "$CONDA_PYTHON" scripts/summarize_resources.py \
        --input-csv "$RESOURCE_CSV" --output-dir "$MONITOR_ROOT" \
        >> "$RESOURCE_LOG" 2>&1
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
mkdir -p "$OUTPUT_ROOT" "$MONITOR_ROOT" "$(dirname "$STATUS")" "$(dirname "$TRAIN_LOG")"
rm -f "$STATUS"
if [[ ! "$TARGET_ITERATIONS" =~ ^[0-9]+$ ]] || [[ "$TARGET_ITERATIONS" -lt 1 ]]; then
  printf 'invalid_target_iterations=%s\n' "$TARGET_ITERATIONS" >&2
  exit 2
fi
if [[ ! "$SAVE_INTERVAL" =~ ^[0-9]+$ ]] || [[ "$SAVE_INTERVAL" -lt 1 ]]; then
  printf 'invalid_save_interval=%s\n' "$SAVE_INTERVAL" >&2
  exit 2
fi
if [[ ! -d "$DATASET_ROOT" || ! -s "$BACKBONE" ]]; then
  printf 'missing_dataset_or_backbone dataset=%s backbone=%s\n' \
    "$DATASET_ROOT" "$BACKBONE" >&2
  exit 2
fi

# 已完整到达目标时只做结构复核后返回，不伪造一次新的资源监控记录。
if [[ -s "$OUTPUT_ROOT/training_summary.json" ]]; then
  "$CONDA_PYTHON" - "$OUTPUT_ROOT/training_summary.json" "$TARGET_ITERATIONS" <<'PY'
import json
import sys
from pathlib import Path

summary = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
target = int(sys.argv[2])
raise SystemExit(0 if summary.get("success") is True and int(summary.get("final_iteration", -1)) == target else 1)
PY
  if [[ "$?" == "0" ]]; then
    printf 'resume: validated completed YOLACT target=%s\n' "$TARGET_ITERATIONS"
    exit 0
  fi
fi

# 若上次异常退出但只读采样器仍活着，拒绝重复启动，不结束任何既有进程。
if [[ -f "$RESOURCE_PID_FILE" ]]; then
  old_resource_pid="$(<"$RESOURCE_PID_FILE")"
  if [[ "$old_resource_pid" =~ ^[0-9]+$ ]] && kill -0 "$old_resource_pid" 2>/dev/null; then
    printf 'resource_monitor_already_running=%s\n' "$old_resource_pid" >&2
    exit 4
  fi
fi
rm -f "$RESOURCE_STOP" "$RESOURCE_STATUS" "$RESOURCE_PID_FILE"
"$CONDA_PYTHON" scripts/monitor_resources.py \
  --output-csv "$RESOURCE_CSV" \
  --project-root "$OUTPUT_ROOT" \
  --stop-file "$RESOURCE_STOP" \
  --completion-status "$RESOURCE_STATUS" \
  --interval-seconds 10 > "$RESOURCE_LOG" 2>&1 &
resource_pid=$!
printf '%s\n' "$resource_pid" > "$RESOURCE_PID_FILE.tmp"
mv "$RESOURCE_PID_FILE.tmp" "$RESOURCE_PID_FILE"

resume_checkpoint="$OUTPUT_ROOT/last_training_checkpoint.pth"
mode=(--random-initialization --backbone-checkpoint "$BACKBONE")
if [[ -s "$resume_checkpoint" ]]; then
  mode=(--resume-checkpoint "$resume_checkpoint")
fi
printf 'yolact_long_train_started=%s target=%s mode=%s monitor_pid=%s\n' \
  "$(date --iso-8601=seconds)" "$TARGET_ITERATIONS" "${mode[0]}" "$resource_pid"
/usr/bin/time -v "$CONDA_PYTHON" scripts/train_yolact.py \
  --repo "$REPO_ROOT" \
  --dataset-root "$DATASET_ROOT" \
  --output-dir "$OUTPUT_ROOT" \
  "${mode[@]}" \
  --device cuda:0 \
  --iterations "$TARGET_ITERATIONS" \
  --save-interval "$SAVE_INTERVAL" \
  --print-interval 20 \
  --batch-size 8 \
  --workers 8 \
  --learning-rate 0.001 \
  --momentum 0.9 \
  --weight-decay 0.0005 \
  --random-seed 20260718 > "$TRAIN_LOG" 2>&1
train_code=$?
if [[ "$train_code" != "0" ]]; then
  printf 'yolact_long_train_failed=%s log=%s\n' "$train_code" "$TRAIN_LOG" >&2
  exit "$train_code"
fi

"$CONDA_PYTHON" - "$OUTPUT_ROOT" "$TARGET_ITERATIONS" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
target = int(sys.argv[2])
summary = json.loads((root / "training_summary.json").read_text(encoding="utf-8"))
if summary.get("success") is not True or int(summary.get("final_iteration", -1)) != target:
    raise RuntimeError("YOLACT长预算摘要未到目标iteration")
checkpoints = sorted(root.glob("checkpoint_iteration_*.pth"))
if not checkpoints or not all(path.stat().st_size > 100_000_000 for path in checkpoints):
    raise RuntimeError("YOLACT迭代checkpoint缺失或为空")
print(f"YOLACT_LONG_TRAIN_OUTPUTS_OK checkpoints={len(checkpoints)}")
PY
validation_code=$?
if [[ "$validation_code" != "0" ]]; then
  printf 'yolact_long_train_output_validation_failed=%s\n' "$validation_code" >&2
  exit "$validation_code"
fi
printf 'yolact_long_train_finished=%s\n' "$(date --iso-8601=seconds)"
