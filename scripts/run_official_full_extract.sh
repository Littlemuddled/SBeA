#!/usr/bin/env bash
set -Eeuo pipefail

REPO_ROOT="${SBEA_CODE_ROOT:-/home/wk_workspace/code/SBeA}"
DATA_ROOT="${SBEA_DATA_ROOT:-/mnt/nas/rat_analyze/SBeA}"
CONDA_BIN="${CONDA_BIN:-/home/miniconda3/bin/conda}"
ARCHIVE="$DATA_ROOT/data/official_full/archive/SBeA_upload_data.zip"
DOWNLOAD_STATUS="$DATA_ROOT/logs/download_official_full_20260718.status"
OUTPUT_DIR="$DATA_ROOT/data/official_full/extracted"
MANIFEST="$DATA_ROOT/data/official_full/archive/extraction_manifest.json"
STATUS="$DATA_ROOT/logs/extract_official_full_20260718.status"

finish() {
  local code=$?
  printf '%s\n' "$code" > "$STATUS"
}
trap finish EXIT

cd "$REPO_ROOT"
printf 'waiting_for_verified_archive=%s\n' "$ARCHIVE"
while [[ ! -f "$ARCHIVE" ]]; do
  if [[ -f "$DOWNLOAD_STATUS" ]] && [[ "$(<"$DOWNLOAD_STATUS")" != "0" ]]; then
    printf 'download_failed_status=%s\n' "$(<"$DOWNLOAD_STATUS")" >&2
    exit 2
  fi
  sleep 60
done
if [[ ! -f "$DOWNLOAD_STATUS" ]] || [[ "$(<"$DOWNLOAD_STATUS")" != "0" ]]; then
  printf 'archive appeared without successful download status\n' >&2
  exit 2
fi

printf 'starting_crc_checked_extraction=%s\n' "$(date --iso-8601=seconds)"
"$CONDA_BIN" run --no-capture-output -n sbea \
  python -m sbea_linux.data_tools.extract_zip \
  --archive "$ARCHIVE" \
  --output-dir "$OUTPUT_DIR" \
  --manifest "$MANIFEST" \
  --progress-members 250
printf 'extraction_finished=%s\n' "$(date --iso-8601=seconds)"
