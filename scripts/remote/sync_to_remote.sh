#!/usr/bin/env bash
set -e

REMOTE_HOST="${REMOTE_HOST:-connect.westc.seetacloud.com}"
REMOTE_PORT="${REMOTE_PORT:-42232}"
REMOTE_USER="${REMOTE_USER:-root}"
REMOTE_DIR="${REMOTE_DIR:-/root/seqrec-project}"

SSH_TARGET="${REMOTE_USER}@${REMOTE_HOST}"

if ! command -v rsync >/dev/null 2>&1; then
  echo "[sync_to_remote] rsync is not installed."
  echo "macOS: brew install rsync"
  echo "Ubuntu/Debian: apt-get update && apt-get install -y rsync"
  exit 1
fi

echo "[sync_to_remote] Syncing project to ${SSH_TARGET}:${REMOTE_DIR}"
echo "[sync_to_remote] Passwords are not stored by this script. Use SSH key auth or enter the password when prompted."

ssh -p "${REMOTE_PORT}" "${SSH_TARGET}" "mkdir -p '${REMOTE_DIR}'"

rsync -az \
  -e "ssh -p ${REMOTE_PORT}" \
  --exclude "data/raw/" \
  --exclude "data/processed/" \
  --exclude "data/processed_beauty/" \
  --exclude "data/processed_toys/" \
  --exclude "checkpoints/" \
  --exclude "results/" \
  --exclude "__pycache__/" \
  --exclude ".git/" \
  --exclude ".DS_Store" \
  --exclude "external/" \
  --exclude "*.pyc" \
  --exclude "*.swp" \
  src configs scripts README.md requirements.txt requirements-mamba.txt \
  "${SSH_TARGET}:${REMOTE_DIR}/"

if [ -f results/aggregate_results.py ]; then
  ssh -p "${REMOTE_PORT}" "${SSH_TARGET}" "mkdir -p '${REMOTE_DIR}/results'"
  rsync -az -e "ssh -p ${REMOTE_PORT}" \
    results/aggregate_results.py \
    "${SSH_TARGET}:${REMOTE_DIR}/results/aggregate_results.py"
fi

echo "[sync_to_remote] Done."
echo "[sync_to_remote] Next: ssh -p ${REMOTE_PORT} ${SSH_TARGET}"
