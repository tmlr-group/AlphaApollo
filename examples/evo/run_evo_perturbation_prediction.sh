set -euo pipefail

export no_proxy=localhost,127.0.0.1
export NO_PROXY=localhost,127.0.0.1
export HF_ENDPOINT=https://hf-mirror.com

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
export PYTHONPATH="${PROJECT_ROOT}/alphaapollo/core/generation:${PROJECT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

CONFIG_PATH="${CONFIG_PATH:-examples/configs/vllm_perturbation_prediction.yaml}"
DATA_DIR="${DATA_DIR:-}"
LOCAL_DIR="${LOCAL_DIR:-./data}"
DATASET_NAME="${DATASET_NAME:-perturbation_prediction}"

if [[ ! -f "${LOCAL_DIR}/${DATASET_NAME}/debug.parquet" || ! -f "${LOCAL_DIR}/${DATASET_NAME}/test.parquet" ]]; then
  if [[ -z "${DATA_DIR}" ]]; then
    echo "Missing processed perturbation prediction parquet files."
    echo "Set DATA_DIR to the directory containing de_train.h5ad, de_test.h5ad, and id_map.csv."
    echo "Example: DATA_DIR=/path/to/openproblems/resources bash examples/evo/run_evo_perturbation_prediction.sh"
    exit 1
  fi

  python3 -m alphaapollo.data_preprocess.prepare_perturbation_prediction \
    --data_dir "${DATA_DIR}" \
    --local_dir "${LOCAL_DIR}" \
    --dataset_name "${DATASET_NAME}"
fi

python3 -m alphaapollo.core.generation.evolving.evolving_main --config "${CONFIG_PATH}"
