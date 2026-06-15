#!/usr/bin/env bash
set -euo pipefail

export no_proxy="${no_proxy:-localhost,127.0.0.1}"
export NO_PROXY="${NO_PROXY:-localhost,127.0.0.1}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_ROOT}"

CONDA_ENV_NAME="${CONDA_ENV_NAME:-alphaapollo}"
if [[ "${SKIP_CONDA_ACTIVATE:-0}" != "1" && "${CONDA_DEFAULT_ENV:-}" != "${CONDA_ENV_NAME}" ]]; then
  if command -v conda >/dev/null 2>&1; then
    eval "$(conda shell.bash hook)"
    conda activate "${CONDA_ENV_NAME}"
  else
    echo "[warn] conda command not found; continuing with the current Python environment."
  fi
fi

export PYTHONPATH="${PROJECT_ROOT}/alphaapollo/core/generation:${PROJECT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

MODEL_PATH="${MODEL_PATH:-/data_4T_3/rqwang/Qwen/Qwen3-4B-Instruct-2507}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-qwen3_4b_inst}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8000}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-262144}"
VLLM_GPU="${VLLM_GPU:-2}"
RUN_GPU="${RUN_GPU:-}"
VLLM_STARTUP_TIMEOUT="${VLLM_STARTUP_TIMEOUT:-600}"
CONFIG_PATH="${CONFIG_PATH:-${PROJECT_ROOT}/examples/configs/vllm_perturbation_prediction_full50.yaml}"

DATA_DIR="${DATA_DIR:-}"
LOCAL_DIR="${LOCAL_DIR:-${PROJECT_ROOT}/data}"
DATASET_NAME="${DATASET_NAME:-perturbation_prediction}"
PROCESSED_DIR="${LOCAL_DIR}/${DATASET_NAME}"

LOG_DIR="${LOG_DIR:-${PROJECT_ROOT}/logs}"
VLLM_LOG_DIR="${VLLM_LOG_DIR:-${LOG_DIR}/vllm}"
EVO_LOG_DIR="${EVO_LOG_DIR:-${LOG_DIR}/evo}"
mkdir -p "${VLLM_LOG_DIR}" "${EVO_LOG_DIR}"

VLLM_LOG_FILE="${VLLM_LOG_FILE:-${VLLM_LOG_DIR}/perturbation_prediction_${SERVED_MODEL_NAME}_${PORT}.log}"
VLLM_PID_FILE="${VLLM_PID_FILE:-${VLLM_LOG_DIR}/perturbation_prediction_${SERVED_MODEL_NAME}_${PORT}.pid}"
EVO_LOG_FILE="${EVO_LOG_FILE:-${EVO_LOG_DIR}/perturbation_prediction_full50.log}"

if [[ "${MODEL_PATH}" == /* || "${MODEL_PATH}" == .* ]]; then
  if [[ ! -f "${MODEL_PATH}/config.json" && ! -f "${MODEL_PATH}/params.json" ]]; then
    echo "[error] MODEL_PATH is not a valid local model directory: ${MODEL_PATH}"
    echo "        Set MODEL_PATH to a Hugging Face model directory containing config.json."
    exit 1
  fi
fi

if [[ ! -f "${CONFIG_PATH}" ]]; then
  echo "[error] Config file not found: ${CONFIG_PATH}"
  exit 1
fi

if [[ ! -f "${PROCESSED_DIR}/test.parquet" ]]; then
  if [[ -z "${DATA_DIR}" ]]; then
    echo "[error] Missing processed full perturbation dataset: ${PROCESSED_DIR}/test.parquet"
    echo "        If raw OpenProblems files are already downloaded, run with:"
    echo "        DATA_DIR=/path/to/openproblems/resources bash scripts/run_perturbation_prediction.sh"
    echo "        DATA_DIR must contain de_train.h5ad, de_test.h5ad, and id_map.csv."
    exit 1
  fi

  echo "[data] Building AlphaApollo perturbation_prediction parquet files from ${DATA_DIR}."
  python -m alphaapollo.data_preprocess.prepare_perturbation_prediction \
    --data_dir "${DATA_DIR}" \
    --local_dir "${LOCAL_DIR}" \
    --dataset_name "${DATASET_NAME}"
fi

vllm_models_url="http://localhost:${PORT}/v1/models"

start_vllm_if_needed() {
  local models_json
  models_json="$(curl -fsS "${vllm_models_url}" 2>/dev/null || true)"
  if [[ -n "${models_json}" ]]; then
    if grep -q "${SERVED_MODEL_NAME}" <<< "${models_json}"; then
      echo "[vllm] Reusing existing service on ${vllm_models_url}."
      return 0
    fi
    echo "[error] A vLLM service is already running on port ${PORT}, but it does not serve ${SERVED_MODEL_NAME}."
    echo "${models_json}"
    exit 1
  fi

  echo "[vllm] Starting ${SERVED_MODEL_NAME} on GPU ${VLLM_GPU}, port ${PORT}."
  # shellcheck disable=SC2086
  CUDA_VISIBLE_DEVICES="${VLLM_GPU}" nohup vllm serve "${MODEL_PATH}" \
    --served-model-name "${SERVED_MODEL_NAME}" \
    --host "${HOST}" \
    --port "${PORT}" \
    --max-model-len "${MAX_MODEL_LEN}" \
    ${VLLM_EXTRA_ARGS:-} \
    > "${VLLM_LOG_FILE}" 2>&1 &
  echo "$!" > "${VLLM_PID_FILE}"

  echo "[vllm] Waiting for service readiness. Log: ${VLLM_LOG_FILE}"
  for _ in $(seq 1 "${VLLM_STARTUP_TIMEOUT}"); do
    models_json="$(curl -fsS "${vllm_models_url}" 2>/dev/null || true)"
    if [[ -n "${models_json}" && "${models_json}" == *"${SERVED_MODEL_NAME}"* ]]; then
      echo "[vllm] Ready."
      return 0
    fi
    sleep 1
  done

  echo "[error] vLLM did not become ready within ${VLLM_STARTUP_TIMEOUT}s."
  echo "[error] Last log lines:"
  tail -n 80 "${VLLM_LOG_FILE}" || true
  exit 1
}

start_vllm_if_needed

echo "[run] OpenProblems Perturbation Prediction, full dataset, 50 evolving rounds"
echo "[run] Config: ${CONFIG_PATH}"
echo "[run] Data: ${PROCESSED_DIR}/test.parquet"
echo "[run] Log: ${EVO_LOG_FILE}"

if [[ -n "${RUN_GPU}" ]]; then
  CUDA_VISIBLE_DEVICES="${RUN_GPU}" python -m alphaapollo.core.generation.evolving.evolving_main \
    --config "${CONFIG_PATH}" "$@" 2>&1 | tee "${EVO_LOG_FILE}"
else
  python -m alphaapollo.core.generation.evolving.evolving_main \
    --config "${CONFIG_PATH}" "$@" 2>&1 | tee "${EVO_LOG_FILE}"
fi
