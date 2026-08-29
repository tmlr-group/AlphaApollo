#!/usr/bin/env bash

set -euo pipefail

if [[ $# -lt 2 ]]; then
  echo "Usage: $0 <preference.parquet> <reference-model> [hydra overrides ...]" >&2
  exit 2
fi

input_path=$1
model_path=$2
shift 2

output_path=${AA_DPO_CACHE_PATH:-${input_path%.parquet}.with_ref.parquet}
nproc_per_node=${AA_DPO_GPUS:-2}

python -m alphaapollo.data_preprocess.prepare_dpo_reference \
  --input "$input_path" \
  --output "$output_path" \
  --model "$model_path" \
  --max-length 2048 \
  --truncation right

torchrun --standalone --nnodes=1 --nproc-per-node="$nproc_per_node" \
  -m alphaapollo.learning.off_policy.main_off_policy \
  --config-name dpo_trainer_informal_math \
  "data.train_files=$output_path" \
  "model.path=$model_path" \
  "alphaapollo.dpo.reference_model_path=$model_path" \
  "$@"
