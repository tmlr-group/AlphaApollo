#!/usr/bin/env bash
set -euo pipefail

python -m alphaapollo.data_preprocess \
  --out runs/prepared_data \
  build aime2024_30

python -m alphaapollo.workflows.main \
  --config examples/workflows/configs/aime24_vanilla.yaml \
  "$@"
