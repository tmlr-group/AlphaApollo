#!/usr/bin/env bash
set -euo pipefail

python -m alphaapollo.data_preprocess.prepare_aime \
  --output-root data

python -m alphaapollo.workflows.main \
  --config examples/aime/configs/aime26_vanilla.yaml \
  "$@"
