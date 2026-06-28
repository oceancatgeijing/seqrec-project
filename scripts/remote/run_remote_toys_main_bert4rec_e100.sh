#!/usr/bin/env bash
set -e

REMOTE_HOST="${REMOTE_HOST:-connect.westc.seetacloud.com}"
REMOTE_PORT="${REMOTE_PORT:-42232}"
REMOTE_USER="${REMOTE_USER:-root}"
REMOTE_DIR="${REMOTE_DIR:-/root/seqrec-project}"

SSH_TARGET="${REMOTE_USER}@${REMOTE_HOST}"
LOG_FILE="logs/toys_main_bert4rec_e100.log"

echo "[run_remote_toys_main_bert4rec_e100] Starting BERT4Rec e100 warm-start run on ${SSH_TARGET}:${REMOTE_PORT}"

ssh -p "${REMOTE_PORT}" "${SSH_TARGET}" "REMOTE_DIR='${REMOTE_DIR}' LOG_FILE='${LOG_FILE}' bash -s" <<'REMOTE'
set -e
cd "${REMOTE_DIR}"
mkdir -p logs
nohup bash -lc '
set -e
cd "${REMOTE_DIR}"
source .venv/bin/activate || true
python -m src.trainers.train --config configs/toys_bert4rec_main_e100.yaml
' > "${LOG_FILE}" 2>&1 < /dev/null &
echo "[run_remote_toys_main_bert4rec_e100] Started. Log: ${REMOTE_DIR}/${LOG_FILE}"
echo "[run_remote_toys_main_bert4rec_e100] Remote log: tail -f ${REMOTE_DIR}/${LOG_FILE}"
echo "[run_remote_toys_main_bert4rec_e100] GPU: watch -n 1 nvidia-smi"
REMOTE
