#!/usr/bin/env bash
set -e

REMOTE_HOST="${REMOTE_HOST:-connect.westc.seetacloud.com}"
REMOTE_PORT="${REMOTE_PORT:-42232}"
REMOTE_USER="${REMOTE_USER:-root}"
REMOTE_DIR="${REMOTE_DIR:-/root/seqrec-project}"

SSH_TARGET="${REMOTE_USER}@${REMOTE_HOST}"

echo "[remote_env_check] Host: ${SSH_TARGET}:${REMOTE_PORT}"
echo "[remote_env_check] Remote dir: ${REMOTE_DIR}"

ssh -p "${REMOTE_PORT}" "${SSH_TARGET}" "REMOTE_DIR='${REMOTE_DIR}' bash -s" <<'REMOTE'
set -e

echo "== pwd =="
pwd

echo "== project dir =="
if [ -d "${REMOTE_DIR}" ]; then
  cd "${REMOTE_DIR}"
  pwd
  source .venv/bin/activate || true
else
  echo "Project dir does not exist yet: ${REMOTE_DIR}"
fi

echo "== python =="
python --version || true

echo "== pip =="
pip --version || true

echo "== nvidia-smi =="
nvidia-smi || true

echo "== torch cuda =="
python - <<'PY' || true
try:
    import torch
    print("torch.__version__:", torch.__version__)
    print("torch.version.cuda:", torch.version.cuda)
    print("torch.cuda.is_available():", torch.cuda.is_available())
    print("device:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "no cuda")
except Exception as exc:
    print("torch check failed:", exc)
    print("Install requirements and a CUDA-enabled PyTorch build if GPU is required.")
PY

echo "== disk =="
df -h || true

echo "== memory =="
free -h || true
REMOTE
