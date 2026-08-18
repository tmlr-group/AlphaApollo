#!/usr/bin/env bash
set -euo pipefail

# shellcheck source=examples/robotics/_issue269_common.sh
source "$(dirname -- "${BASH_SOURCE[0]}")/_issue269_common.sh"

export ISSUE269_CONDITION_ROOT="$ISSUE269_RUN_ROOT/direct"
python -m examples.robotics.issue269.run_all \
  --condition direct \
  "$@"
