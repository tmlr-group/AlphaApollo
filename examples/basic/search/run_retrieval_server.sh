#!/usr/bin/env bash
set -euo pipefail

if [[ -z "${SEARCH_R1_DATA_DIR:-}" ]]; then
  echo "Set SEARCH_R1_DATA_DIR to the directory containing e5_Flat.index." >&2
  exit 2
fi

search_script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
search_index_path="${SEARCH_R1_INDEX_PATH:-${SEARCH_R1_DATA_DIR}/e5_Flat.index}"
search_corpus_path="${SEARCH_R1_CORPUS_PATH:-${SEARCH_R1_DATA_DIR}/corpus/wiki_dump.jsonl}"
search_model="${SEARCH_R1_MODEL:-intfloat/e5-base-v2}"
search_device="${SEARCH_R1_DEVICE:-cuda}"
search_port="${SEARCH_R1_PORT:-8000}"
search_python="${SEARCH_R1_PYTHON:-python}"

search_args=(
  --index-path "${search_index_path}"
  --corpus-path "${search_corpus_path}"
  --retriever-model "${search_model}"
  --device "${search_device}"
  --topk 3
  --port "${search_port}"
)

if [[ "${SEARCH_R1_FAISS_GPU:-0}" == "1" ]]; then
  search_args+=(--faiss-gpu)
fi

exec "${search_python}" "${search_script_dir}/retriever/retrieval_server.py" "${search_args[@]}"
