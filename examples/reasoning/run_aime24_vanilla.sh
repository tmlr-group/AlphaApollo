#!/usr/bin/env bash
set -euo pipefail

python -m alphaapollo.workflows.main \
  --config examples/reasoning/configs/aime24_vanilla.yaml \
  "$@"
