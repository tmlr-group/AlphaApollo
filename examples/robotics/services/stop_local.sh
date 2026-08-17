#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
STATE_DIR="${ALPHAAPOLLO_ROBOTICS_STATE_DIR:-${ROOT_DIR}/.alphaapollo-robotics}"

for name in vla perception; do
  pid_file="${STATE_DIR}/${name}.pid"
  if [[ -f "${pid_file}" ]]; then
    pid="$(<"${pid_file}")"
    kill "${pid}" 2>/dev/null || true
    rm -f "${pid_file}"
  fi
done

echo "stopped robotics demo services"
