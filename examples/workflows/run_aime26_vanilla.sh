#!/usr/bin/env bash
set -euo pipefail

python -m alphaapollo.data_preprocess \
  --out runs/prepared_data \
  build aime2026_30

python -m alphaapollo.workflows.main \
  --config examples/workflows/configs/aime26_vanilla.yaml \
  "$@"
