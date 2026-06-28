#!/usr/bin/env bash
set -e

RAW_DIR="data/raw"
FILE_PATH="${RAW_DIR}/Toys_and_Games_5.json.gz"
PRIMARY_URL="https://datarepo.eng.ucsd.edu/mcauley_group/data/amazon_v2/categoryFilesSmall/Toys_and_Games_5.json.gz"
FALLBACK_URL="https://mcauleylab.ucsd.edu/public_datasets/data/amazon_v2/categoryFilesSmall/Toys_and_Games_5.json.gz"

is_valid_gzip() {
  [[ -s "${FILE_PATH}" ]] && gzip -t "${FILE_PATH}" >/dev/null 2>&1
}

echo "[download_toys] Preparing ${RAW_DIR}"
mkdir -p "${RAW_DIR}"

if is_valid_gzip; then
  echo "[download_toys] Found existing valid gzip file: ${FILE_PATH}"
  exit 0
fi

if [[ -e "${FILE_PATH}" ]]; then
  echo "[download_toys] Existing file is empty or invalid, re-downloading: ${FILE_PATH}"
fi

echo "[download_toys] Downloading Toys and Games 5-core dataset"
echo "[download_toys] Primary URL: ${PRIMARY_URL}"
if ! curl -fL -o "${FILE_PATH}" "${PRIMARY_URL}"; then
  echo "[download_toys] Primary URL failed, trying fallback URL"
  echo "[download_toys] Fallback URL: ${FALLBACK_URL}"
  curl -fL -o "${FILE_PATH}" "${FALLBACK_URL}"
fi

if ! is_valid_gzip; then
  echo "[download_toys] ERROR: download failed or file is not a valid gzip: ${FILE_PATH}" >&2
  exit 1
fi

echo "[download_toys] Download complete: ${FILE_PATH}"
