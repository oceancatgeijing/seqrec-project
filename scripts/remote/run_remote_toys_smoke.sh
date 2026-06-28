#!/usr/bin/env bash
set -e

REMOTE_HOST="${REMOTE_HOST:-connect.westc.seetacloud.com}"
REMOTE_PORT="${REMOTE_PORT:-42232}"
REMOTE_USER="${REMOTE_USER:-root}"
REMOTE_DIR="${REMOTE_DIR:-/root/seqrec-project}"

SSH_TARGET="${REMOTE_USER}@${REMOTE_HOST}"

echo "[run_remote_toys_smoke] Running smoke test on ${SSH_TARGET}:${REMOTE_PORT}"

ssh -p "${REMOTE_PORT}" "${SSH_TARGET}" "REMOTE_DIR='${REMOTE_DIR}' bash -s" <<'REMOTE'
set -e
cd "${REMOTE_DIR}"
source .venv/bin/activate || true

echo "== compileall =="
python -m compileall src scripts results/aggregate_results.py

echo "== bash syntax =="
bash -n scripts/*.sh scripts/remote/*.sh

echo "== download Toys =="
bash scripts/download_toys.sh

echo "== preprocess Toys =="
bash scripts/run_toys_preprocess.sh

echo "== collect tiny summary placeholder =="
python scripts/collect_toys_tiny_results.py

echo "[run_remote_toys_smoke] Done."
REMOTE
