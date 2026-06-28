#!/usr/bin/env bash
set -e

REMOTE_HOST="${REMOTE_HOST:-connect.westc.seetacloud.com}"
REMOTE_PORT="${REMOTE_PORT:-42232}"
REMOTE_USER="${REMOTE_USER:-root}"
REMOTE_DIR="${REMOTE_DIR:-/root/seqrec-project}"

SSH_TARGET="${REMOTE_USER}@${REMOTE_HOST}"
WITH_CHECKPOINTS=0

for arg in "$@"; do
  case "${arg}" in
    --with-checkpoints)
      WITH_CHECKPOINTS=1
      ;;
    -h|--help)
      echo "Usage: bash scripts/remote/sync_results_from_remote.sh [--with-checkpoints]"
      exit 0
      ;;
    *)
      echo "Unknown argument: ${arg}"
      exit 1
      ;;
  esac
done

if ! command -v rsync >/dev/null 2>&1; then
  echo "[sync_results_from_remote] rsync is not installed."
  echo "macOS: brew install rsync"
  echo "Ubuntu/Debian: apt-get update && apt-get install -y rsync"
  exit 1
fi

mkdir -p results
echo "[sync_results_from_remote] Pulling results from ${SSH_TARGET}:${REMOTE_DIR}/results/"
rsync -az -e "ssh -p ${REMOTE_PORT}" "${SSH_TARGET}:${REMOTE_DIR}/results/" "results/"

if [ "${WITH_CHECKPOINTS}" -eq 1 ]; then
  mkdir -p checkpoints
  echo "[sync_results_from_remote] Pulling best_model.pt checkpoints."
  rsync -az -e "ssh -p ${REMOTE_PORT}" \
    --include "*/" \
    --include "best_model.pt" \
    --exclude "*" \
    "${SSH_TARGET}:${REMOTE_DIR}/checkpoints/" "checkpoints/"
else
  echo "[sync_results_from_remote] Skipping checkpoints. Use --with-checkpoints to pull best_model.pt files."
fi

echo "[sync_results_from_remote] Done."
