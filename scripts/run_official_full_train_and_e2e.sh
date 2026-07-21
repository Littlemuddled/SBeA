#!/usr/bin/env bash
set -Eeuo pipefail

# 公开全量数据的统一 Python 训练→推理→3D→行为图谱长任务。
REPO_ROOT="${SBEA_CODE_ROOT:-/home/wk_workspace/code/SBeA}"
DATA_ROOT="${SBEA_DATA_ROOT:-/mnt/nas/rat_analyze/SBeA}"
CONDA_BIN="${CONDA_BIN:-/home/miniconda3/bin/conda}"
PREPARE_STATUS="${SBEA_PREPARE_STATUS:-$DATA_ROOT/logs/prepare_official_full_20260718.status}"
STATUS="${SBEA_TRAIN_STATUS:-$DATA_ROOT/logs/official_full_train_and_e2e_20260718.status}"
CONFIG="$REPO_ROOT/configs/official_full_from_initial_e2e.yaml"

finish() {
  local code=$?
  printf '%s\n' "$code" > "$STATUS"
}
trap finish EXIT

cd "$REPO_ROOT"
printf 'waiting_for_full_preparation=%s\n' "$PREPARE_STATUS"
while [[ ! -f "$PREPARE_STATUS" ]] || [[ "$(<"$PREPARE_STATUS")" != "0" ]]; do
  if [[ -f "$PREPARE_STATUS" ]] && [[ "$(<"$PREPARE_STATUS")" != "0" ]]; then
    printf 'preparation_failed_status=%s\n' "$(<"$PREPARE_STATUS")" >&2
    exit 2
  fi
  sleep 60
done

export TORCH_HOME="$DATA_ROOT/cache/torch"
export XDG_CACHE_HOME="$DATA_ROOT/cache/xdg"
mkdir -p "$TORCH_HOME" "$XDG_CACHE_HOME"
printf 'full_e2e_started=%s\n' "$(date --iso-8601=seconds)"
nvidia-smi --query-gpu=name,memory.total,memory.used,utilization.gpu \
  --format=csv,noheader

# 配置器只豁免同一流水线中由前序训练阶段生成的三个精确模型路径；所有外部输入、
# 初始化权重和数据集仍在入口严格检查，每个阶段再检查即时产物。
"$CONDA_BIN" run --no-capture-output -n sbea \
  python scripts/run_pipeline.py \
  --config "$CONFIG" \
  --device cuda:0

# 整条链路结束后重新开启完整存在性校验，并严格解码所有可视化清单。
OUTPUT_ROOT="$DATA_ROOT/outputs/official_full_from_initial_e2e_20260718"
"$CONDA_BIN" run --no-capture-output -n sbea \
  python scripts/run_pipeline.py \
  --config "$CONFIG" \
  --device cuda:0 \
  --validate-only
"$CONDA_BIN" run --no-capture-output -n sbea \
  python scripts/validate_visual_outputs.py \
  --output-dir "$OUTPUT_ROOT"
printf 'full_e2e_finished=%s\n' "$(date --iso-8601=seconds)"
