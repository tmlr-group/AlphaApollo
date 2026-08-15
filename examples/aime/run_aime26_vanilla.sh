#!/usr/bin/env bash
set -euo pipefail

# The dataset identity lives here, not in the preparer: this script is what
# records which AIME build the configs below expect.
python -m alphaapollo.data_preprocess.prepare_aime \
  --data-source MathArena/aime_2026 \
  --dataset-name aime2026_30 \
  --output-root data

python -m alphaapollo.workflows.main \
  --config examples/aime/configs/aime26_vanilla.yaml \
  "$@"
