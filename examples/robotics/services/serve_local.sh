#!/usr/bin/env bash
# Start the two deterministic MCP fixture services for the LIBERO demo.
#
# The demo is only usable when both services actually answer, so success is
# reported only after each process is alive and its port accepts a connection.
# On failure this prints the tail of the service log, stops and forgets every
# process this run started, and exits non-zero.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
SERVICE_DIR="${ROOT_DIR}/examples/robotics/services"
STATE_DIR="${ALPHAAPOLLO_ROBOTICS_STATE_DIR:-${ROOT_DIR}/.alphaapollo-robotics}"
PYTHON_BIN="${PYTHON_BIN:-python}"
HOST="${ALPHAAPOLLO_MCP_HOST:-127.0.0.1}"
READY_TIMEOUT_S="${ALPHAAPOLLO_ROBOTICS_READY_TIMEOUT_S:-20}"

mkdir -p "${STATE_DIR}"
STARTED=()

# A PID file records a claim, not a fact: a service that crashed or was killed
# leaves one behind, and its PID may since have been reused. Only a live
# process still running the recorded script counts as running; a stale pair of
# files is cleared here so it cannot block every later run.
live_pid() {
  local name="$1"
  local pid_file="${STATE_DIR}/${name}.pid"
  local cmd_file="${STATE_DIR}/${name}.cmd"
  if [[ -f "${pid_file}" && -f "${cmd_file}" ]]; then
    local pid script
    pid="$(<"${pid_file}")"
    script="$(<"${cmd_file}")"
    if [[ "${pid}" =~ ^[0-9]+$ ]] &&
      ps -o command= -p "${pid}" 2>/dev/null | grep -qF -- "${script}"; then
      printf '%s' "${pid}"
      return 0
    fi
  fi
  rm -f "${pid_file}" "${cmd_file}"
  return 1
}

# An open TCP port proves only that something is listening -- possibly the very
# process holding the address our service is failing to bind. Require an HTTP
# answer from the MCP endpoint itself; any status code counts, because FastMCP
# rejects a bare GET but only a running server can reject it.
endpoint_answers() {
  "${PYTHON_BIN}" - "${HOST}" "$1" <<'PY'
import sys
import urllib.error
import urllib.request

url = f"http://{sys.argv[1]}:{int(sys.argv[2])}/mcp"
try:
    urllib.request.urlopen(url, timeout=2.0)
except urllib.error.HTTPError:
    sys.exit(0)
except OSError:
    sys.exit(1)
sys.exit(0)
PY
}

discard_started() {
  local name pid_file
  for name in "${STARTED[@]:-}"; do
    [[ -n "${name}" ]] || continue
    pid_file="${STATE_DIR}/${name}.pid"
    if [[ -f "${pid_file}" ]]; then
      kill "$(<"${pid_file}")" 2>/dev/null || true
    fi
    rm -f "${pid_file}" "${STATE_DIR}/${name}.cmd"
  done
}

start_service() {
  local name="$1" script="${SERVICE_DIR}/$2" port="$3"
  nohup "${PYTHON_BIN}" "${script}" --host "${HOST}" --port "${port}" \
    >"${STATE_DIR}/${name}.log" 2>&1 &
  local pid=$!
  printf '%s\n' "${pid}" >"${STATE_DIR}/${name}.pid"
  printf '%s\n' "${script}" >"${STATE_DIR}/${name}.cmd"
  STARTED+=("${name}")

  # Give a bind failure ("address already in use") time to kill the process
  # before the first probe, so a port held by someone else cannot be read as
  # our service being up. Both conditions are then required, and liveness is
  # rechecked after the endpoint answers.
  sleep 1
  local deadline=$((SECONDS + READY_TIMEOUT_S)) reason=""
  while :; do
    if ! kill -0 "${pid}" 2>/dev/null; then
      reason="the process exited"
      break
    fi
    if endpoint_answers "${port}" && kill -0 "${pid}" 2>/dev/null; then
      return 0
    fi
    if ((SECONDS >= deadline)); then
      reason="http://${HOST}:${port}/mcp did not answer within ${READY_TIMEOUT_S}s"
      break
    fi
    sleep 0.2
  done
  echo "robotics demo ${name} service failed to start: ${reason}" >&2
  echo "--- last 20 lines of ${STATE_DIR}/${name}.log ---" >&2
  tail -n 20 "${STATE_DIR}/${name}.log" >&2 || true
  discard_started
  exit 1
}

for service in vla perception; do
  if running="$(live_pid "${service}")"; then
    echo "robotics demo ${service} service is already running (pid ${running});" \
      "run stop_local.sh first" >&2
    exit 1
  fi
done

start_service vla vla_server.py "${ALPHAAPOLLO_VLA_PORT:-8002}"
start_service perception sam3_server.py "${ALPHAAPOLLO_PERCEPTION_PORT:-8003}"

echo "started demo VLA and perception services; logs: ${STATE_DIR}"
