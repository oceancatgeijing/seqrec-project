#!/usr/bin/env bash
set -e

REMOTE_HOST="${REMOTE_HOST:-connect.westc.seetacloud.com}"
REMOTE_PORT="${REMOTE_PORT:-42232}"
REMOTE_USER="${REMOTE_USER:-root}"
REMOTE_DIR="${REMOTE_DIR:-/root/seqrec-project}"

SSH_TARGET="${REMOTE_USER}@${REMOTE_HOST}"
LOG_FILE="logs/remote_toys_tiny.log"

echo "[run_remote_toys_tiny] Starting remote tiny experiment on ${SSH_TARGET}:${REMOTE_PORT}"

ssh -p "${REMOTE_PORT}" "${SSH_TARGET}" "REMOTE_DIR='${REMOTE_DIR}' LOG_FILE='${LOG_FILE}' bash -s" <<'REMOTE'
set -e
cd "${REMOTE_DIR}"
mkdir -p logs
nohup bash -lc '
set -e
cd "${REMOTE_DIR}"
source .venv/bin/activate || true
bash scripts/run_toys_tiny_baselines.sh
bash scripts/run_toys_tiny_gru4rec.sh
bash scripts/run_toys_tiny_sasrec.sh
bash scripts/run_toys_tiny_bert4rec.sh
python scripts/collect_toys_tiny_results.py
' > "${LOG_FILE}" 2>&1 < /dev/null &
echo "[run_remote_toys_tiny] Started. Log: ${REMOTE_DIR}/${LOG_FILE}"
echo "[run_remote_toys_tiny] View log: ssh -p ${REMOTE_PORT:-42232} root@${REMOTE_HOST:-connect.westc.seetacloud.com} 'tail -f ${REMOTE_DIR}/${LOG_FILE}'"
REMOTE
