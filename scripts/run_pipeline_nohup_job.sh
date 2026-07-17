#!/usr/bin/env bash
set -uo pipefail

if [[ "$#" -ne 3 ]]; then
  echo "usage: $0 CONFIG DEVICE LOG_PREFIX" >&2
  exit 2
fi

CONFIG="$1"
DEVICE="$2"
PREFIX="$3"
ROOT="${SBEA_CODE_ROOT:-/home/wk_workspace/code/SBeA}"
PY="${SBEA_PYTHON:-/home/miniconda3/envs/sbea/bin/python}"
LOG_PATH="${PREFIX}.log"
STATUS_PATH="${PREFIX}.status"
PID_PATH="${PREFIX}.pid"

if [[ ! -f "$CONFIG" ]]; then
  echo "configuration does not exist: $CONFIG" >&2
  exit 2
fi
if [[ "$PREFIX" != /* ]]; then
  echo "LOG_PREFIX must be an absolute path: $PREFIX" >&2
  exit 2
fi
mkdir -p "$(dirname "$PREFIX")"
if [[ -f "$PID_PATH" ]]; then
  previous_pid="$(tr -d '[:space:]' < "$PID_PATH")"
  if [[ "$previous_pid" =~ ^[0-9]+$ ]] && kill -0 "$previous_pid" 2>/dev/null; then
    echo "job is already running with PID $previous_pid" >&2
    exit 2
  fi
fi

printf '%s\n' "$$" > "${PID_PATH}.tmp"
mv "${PID_PATH}.tmp" "$PID_PATH"
rm -f "$STATUS_PATH"
exec > "$LOG_PATH" 2>&1

finish() {
  code="$?"
  printf '%s\n' "$code" > "${STATUS_PATH}.tmp"
  mv "${STATUS_PATH}.tmp" "$STATUS_PATH"
}
trap finish EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

export PATH="$(dirname "$PY"):$PATH"
export LD_LIBRARY_PATH="/home/miniconda3/envs/sbea/lib:/home/miniconda3/envs/sbea/lib/python3.9/site-packages/torch/lib:${LD_LIBRARY_PATH:-}"
cd "$ROOT"

echo "started_at=$(date --iso-8601=seconds)"
echo "pid=$$"
echo "config=$CONFIG"
echo "device=$DEVICE"
/usr/bin/time -f 'elapsed_seconds=%e\nmaximum_resident_kb=%M' \
  "$PY" scripts/run_pipeline.py --config "$CONFIG" --device "$DEVICE"
code="$?"
echo "finished_at=$(date --iso-8601=seconds)"
exit "$code"
