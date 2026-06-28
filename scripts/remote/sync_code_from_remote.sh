#!/usr/bin/env bash
set -e

REMOTE_HOST="${REMOTE_HOST:-connect.westc.seetacloud.com}"
REMOTE_PORT="${REMOTE_PORT:-42232}"
REMOTE_USER="${REMOTE_USER:-root}"
REMOTE_DIR="${REMOTE_DIR:-/root/seqrec-project}"

SSH_TARGET="${REMOTE_USER}@${REMOTE_HOST}"
APPLY=0

for arg in "$@"; do
  case "${arg}" in
    --apply)
      APPLY=1
      ;;
    -h|--help)
      echo "Usage: bash scripts/remote/sync_code_from_remote.sh [--apply]"
      echo "Default mode is dry-run. Use --apply to actually sync code files."
      exit 0
      ;;
    *)
      echo "Unknown argument: ${arg}"
      exit 1
      ;;
  esac
done

if ! command -v rsync >/dev/null 2>&1; then
  echo "[sync_code_from_remote] rsync is not installed."
  echo "macOS: brew install rsync"
  echo "Ubuntu/Debian: apt-get update && apt-get install -y rsync"
  exit 1
fi

RSYNC_FLAGS=(-az --itemize-changes)
if [ "${APPLY}" -eq 0 ]; then
  RSYNC_FLAGS+=(--dry-run)
  echo "[sync_code_from_remote] Dry-run mode. No local files will be changed."
  echo "[sync_code_from_remote] Re-run with --apply to sync these changes."
else
  echo "[sync_code_from_remote] Apply mode. Code files may be overwritten by remote versions."
fi

echo "[sync_code_from_remote] Pulling code from ${SSH_TARGET}:${REMOTE_DIR}"
echo "[sync_code_from_remote] Passwords are not stored by this script. Use SSH key auth or enter the password when prompted."

rsync "${RSYNC_FLAGS[@]}" \
  -e "ssh -p ${REMOTE_PORT}" \
  --exclude "data/" \
  --exclude "results/" \
  --exclude "checkpoints/" \
  --exclude "logs/" \
  --exclude ".venv/" \
  --exclude "__pycache__/" \
  --exclude ".git/" \
  --exclude ".DS_Store" \
  --exclude "*.pyc" \
  --exclude "*.swp" \
  "${SSH_TARGET}:${REMOTE_DIR}/src" \
  "${SSH_TARGET}:${REMOTE_DIR}/configs" \
  "${SSH_TARGET}:${REMOTE_DIR}/scripts" \
  "${SSH_TARGET}:${REMOTE_DIR}/README.md" \
  "${SSH_TARGET}:${REMOTE_DIR}/requirements.txt" \
  ./

if [ "${APPLY}" -eq 0 ]; then
  echo "[sync_code_from_remote] Dry-run complete."
else
  echo "[sync_code_from_remote] Sync complete."
fi
