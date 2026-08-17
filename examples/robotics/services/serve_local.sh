#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
STATE_DIR="${ALPHAAPOLLO_ROBOTICS_STATE_DIR:-${ROOT_DIR}/.alphaapollo-robotics}"
mkdir -p "${STATE_DIR}"

if [[ -f "${STATE_DIR}/vla.pid" || -f "${STATE_DIR}/perception.pid" ]]; then
  echo "robotics demo services appear to be running; use stop_local.sh first" >&2
  exit 1
fi

PYTHON_BIN="${PYTHON_BIN:-python}"
nohup "${PYTHON_BIN}" "${ROOT_DIR}/examples/robotics/services/vla_server.py" \
  --host "${ALPHAAPOLLO_MCP_HOST:-127.0.0.1}" \
  --port "${ALPHAAPOLLO_VLA_PORT:-8002}" \
  >"${STATE_DIR}/vla.log" 2>&1 &
echo $! >"${STATE_DIR}/vla.pid"

nohup "${PYTHON_BIN}" "${ROOT_DIR}/examples/robotics/services/sam3_server.py" \
  --host "${ALPHAAPOLLO_MCP_HOST:-127.0.0.1}" \
  --port "${ALPHAAPOLLO_PERCEPTION_PORT:-8003}" \
  >"${STATE_DIR}/perception.log" 2>&1 &
echo $! >"${STATE_DIR}/perception.pid"

echo "started demo VLA and perception services; logs: ${STATE_DIR}"
