---
id: environment-search
title: Search
description: Configure the Search-R1 retrieval service, prepare QA data, and run tool-calling rollouts through AlphaApollo.
sidebar_position: 3
---

# Search

## Overview

The Search environment is a text-only question-answering environment ported from
`verl-agent`. At each turn the model either queries an external retriever or
returns a final answer:

```text
<search>query text</search>
<answer>short final answer</answer>
```

Search results are returned inside `<information>...</information>`. Intermediate
searches receive zero reward. A final answer receives reward `1` when its
normalized exact match equals one of the dataset targets, otherwise `0`.

## AlphaApollo integration

| Component | Responsibility |
| --- | --- |
| `make_envs` | Selects Search when `env.env_name` contains `search`. |
| `SearchVectorEnv` | Runs independent sessions in a thread pool and distributes multiple retriever URLs round-robin. |
| `SearchEnvironmentManager` | Maintains query/result history and builds the per-step prompt. |
| `search_projection` | Extracts exactly one `<search>` or `<answer>` block and flags ambiguous output. |
| Retrieval service | Performs dense or BM25 retrieval through an HTTP `POST /retrieve` endpoint. |

The AlphaApollo training process does not load FAISS or the corpus. The
retrieval service is a separate process, matching `verl-agent`; it can run in a
dedicated Python environment and on different GPUs or hosts. AlphaApollo ships
the reference E5/FAISS service under `examples/_unowned/search/retriever/`, so a separate
`verl-agent` checkout is not required.

## Install the AlphaApollo side

From the repository root:

```bash
conda activate alphaapollo
pip install -e third_party/verl --no-deps
pip install -e '.[search]'
```

The `search` extra installs the HTTP client dependency. For a CPU FAISS index,
install the retriever dependencies in the environment that will host the
service:

```bash
pip install -e '.[search-retriever]'
```

For a GPU FAISS index, install a CUDA-compatible `faiss-gpu` build instead of
`faiss-cpu` and launch with `SEARCH_R1_FAISS_GPU=1`.

## Prepare the QA dataset

The bundled preprocessing script downloads the same Search-R1-compatible
dataset used by `verl-agent` and writes `env_kwargs` containing `question`,
`ground_truth`, and `data_source`:

```bash
python examples/_unowned/data_preprocess/preprocess_search_r1_dataset.py \
  --local-dir ~/data/searchR1_processed_direct
```

The resulting files are:

```text
~/data/searchR1_processed_direct/train.parquet
~/data/searchR1_processed_direct/test.parquet
```

Use them as `data.train_files` and `data.val_files` in the training config.

## Run a retrieval service

`verl-agent` uses the `PeterJinGo/wiki-18-e5-index` FAISS index and the
`PeterJinGo/wiki-18-corpus` corpus. Download and prepare both with the bundled
script. Allow roughly 160 GB while retaining the downloaded parts and archive:

```bash
python examples/_unowned/search/retriever/download_search_r1.py \
  --local-dir /path/to/searchR1
```

The upstream compressed corpus contains a tar archive despite its `.jsonl.gz`
name. The bundled downloader handles both decompression and tar extraction. If
the files were prepared with the original verl-agent commands and
`wiki-18.jsonl` is reported as a `POSIX tar archive`, extract it once:

```bash
mkdir -p /path/to/searchR1/corpus
tar -xf /path/to/searchR1/wiki-18.jsonl \
  -C /path/to/searchR1/corpus \
  --strip-components=4 \
  data00/jiajie_jin/flashrag_indexes/wiki_dpr_100w/wiki_dump.jsonl
```

Start the server. FAISS remains on CPU by default; the E5 query encoder uses
the device selected by `SEARCH_R1_DEVICE`:

```bash
SEARCH_R1_DATA_DIR=/path/to/searchR1 \
SEARCH_R1_DEVICE=cuda \
bash examples/_unowned/search/retriever/retrieval_launch.sh
```

The first launch converts the JSONL corpus to Hugging Face Datasets' Arrow
cache and can take several minutes. Set `HF_DATASETS_CACHE` to a large local
filesystem if the default cache is too small. The service listens at
`http://127.0.0.1:8000`; verify both readiness and retrieval before training:

```bash
curl -s http://127.0.0.1:8000/health
curl -s http://127.0.0.1:8000/retrieve \
  -H 'Content-Type: application/json' \
  -d '{"query":"capital of China","topk":3,"return_scores":true}'
```

## Configuration

Start from [the Search environment fragment](../../examples/_unowned/configs/environments/search.yaml):

```yaml
data:
  train_files: ~/data/searchR1_processed_direct/train.parquet
  val_files: ~/data/searchR1_processed_direct/test.parquet
  train_batch_size: 32
  val_batch_size: 64

env:
  env_name: search
  seed: 0
  max_steps: 4
  history_length: 4
  rollout:
    n: 5
  resources_per_worker:
    num_cpus: 0.1
  search:
    search_url: http://127.0.0.1:8000/retrieve
    topk: 3
    timeout: 60
    log_requests: false
```

`search_url` may also be a YAML list. Sessions are assigned to endpoints in
round-robin order, which allows several retrieval servers to share load.

## Output requirements

A valid response contains exactly one complete, non-empty `<search>` or
`<answer>` block. If both action types occur, either tag occurs more than once,
or neither block is complete, `is_action_valid` is false. The manager also
publishes `is_response_format_valid` and `is_env_action_valid`, consistent with
the other AlphaApollo environments. The extracted first block is still sent to
the environment so invalid-action penalties can be applied by the trainer.
