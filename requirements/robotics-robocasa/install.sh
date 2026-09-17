#!/usr/bin/env bash
set -euo pipefail
readonly ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
arguments=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --env)
      [[ "${2:-}" == robocasa || "${2:-}" == robocasa365 ]] || {
        echo "RoboCasa installer: expected --env robocasa" >&2; exit 2;
      }
      shift 2 ;;
    *) arguments+=("$1"); shift ;;
  esac
done
exec bash "$ROOT/robotics/install.sh" --env robocasa "${arguments[@]}"
