#!/usr/bin/env bash
set -euo pipefail

# shellcheck source=examples/robotics/_issue269_common.sh
source "$(dirname -- "${BASH_SOURCE[0]}")/_issue269_common.sh"

command -v pi >/dev/null 2>&1 || {
  echo "pi is required for the bounded codex_via_pi runtime" >&2
  exit 127
}

export ISSUE269_CONDITION_ROOT="$ISSUE269_RUN_ROOT/codex_pi05_only"
python -m examples.robotics.issue269.run_all \
  --condition codex_pi05_only \
  "$@"
