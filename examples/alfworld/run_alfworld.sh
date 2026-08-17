#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$repo_root"

python -m alphaapollo.learning.on_policy.main_on_policy \
  --config-dir "$repo_root/examples/alfworld/configs" \
  --config-name train \
  "$@"
