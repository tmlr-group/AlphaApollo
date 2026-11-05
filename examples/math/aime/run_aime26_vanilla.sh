#!/usr/bin/env bash
set -euo pipefail

# shellcheck source=examples/math/aime/_aime26_common.sh
source "$(dirname -- "${BASH_SOURCE[0]}")/_aime26_common.sh"

python -m alphaapollo.workflows.main \
  --config examples/math/aime/configs/aime26_vanilla.yaml \
  "$@"
