#!/usr/bin/env bash
# Stop the demo services that serve_local.sh started.
#
# A recorded PID may name a process that already exited and whose number has
# been reused, so every signal is guarded by the script path recorded beside
# it: this never kills a process it did not start, and it reports per service
# what actually happened instead of one unconditional success line.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
STATE_DIR="${ALPHAAPOLLO_ROBOTICS_STATE_DIR:-${ROOT_DIR}/.alphaapollo-robotics}"

stopped=0
for name in vla perception; do
  pid_file="${STATE_DIR}/${name}.pid"
  cmd_file="${STATE_DIR}/${name}.cmd"
  if [[ ! -f "${pid_file}" ]]; then
    echo "${name}: no recorded process"
    continue
  fi
  pid="$(<"${pid_file}")"
  script=""
  if [[ -f "${cmd_file}" ]]; then
    script="$(<"${cmd_file}")"
  fi
  if [[ -z "${script}" ]]; then
    echo "${name}: pid ${pid} has no recorded command line; not signalling it" >&2
    rm -f "${pid_file}"
    continue
  fi
  if [[ ! "${pid}" =~ ^[0-9]+$ ]] ||
    ! ps -o command= -p "${pid}" 2>/dev/null | grep -qF -- "${script}"; then
    echo "${name}: pid ${pid} is not running ${script}; clearing the stale record"
    rm -f "${pid_file}" "${cmd_file}"
    continue
  fi
  if kill "${pid}"; then
    echo "${name}: stopped pid ${pid}"
    stopped=$((stopped + 1))
  else
    echo "${name}: failed to signal pid ${pid}" >&2
  fi
  rm -f "${pid_file}" "${cmd_file}"
done

echo "stopped ${stopped} robotics demo service(s)"
