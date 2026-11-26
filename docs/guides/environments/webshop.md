---
id: environment-webshop
title: WebShop
description: Historical WebShop setup for reproducing archived runs.
sidebar_position: 2
---

# WebShop

> WebShop has been retired from Apollo. Use the
> [source snapshot with WebShop](https://github.com/tmlr-group/AlphaApollo/tree/5c515f7fa1b5148799c1018273ca7ec92dbf17d3)
> with the recorded dependencies for historical reproduction.
>
> Historical reference: This guide records the former grouped training-environment integration. The removed `make_envs` API is not a current Apollo entry point. Commands, paths, environment claims, and test
> counts below describe that earlier state, not acceptance of the current release.
> Use [current installation](../../../INSTALL.md) and [canonical ownership](../../architecture/layout.md)
> for the supported package boundaries.

## Overview

WebShop is a text-based e-commerce interaction environment. An agent receives a shopping instruction containing constraints such as attributes, category, price, or intended use. It must search for products, open product pages, select options, and complete a purchase.

The environment exposes two primary action forms:

```text
search[query]
click[clickable page text]
```

WebShop is useful for evaluating long-horizon planning, query reformulation, page understanding, constraint satisfaction, and sparse-reward learning.

The historical checkout vendored the WebShop runtime ported from `verl-agent` under:

```text
third_party/webshop/
```

The [source provenance record](https://github.com/tmlr-group/AlphaApollo/blob/5c515f7fa1b5148799c1018273ca7ec92dbf17d3/alphaapollo/tool_execution/environments/webshop/UPSTREAM.md)
records the upstream commit, snapshot details and license.

## Available backends

| Backend | Configuration | Use case |
| --- | --- | --- |
| Local Ray backend | `env.webshop.backend: local` | Default. Runs a vendored `WebAgentTextEnv` directly inside each Ray actor, without a separate web service. |
| HTTP service backend | `env.webshop.backend: service` | Use when WebShop is deployed separately or when its legacy dependencies must be isolated. |

This guide focuses on the default local backend.

## AlphaApollo integration

| Component | Responsibility |
| --- | --- |
| `make_envs` | Creates training and validation environments when `env.env_name` contains `webshop`. |
| `WebShopLocalVectorEnv` | Creates one Ray actor per environment instance. Rollouts in the same group use the same goal. |
| `WebShopEnvironmentManager` | Extracts the shopping task, maintains history, and builds prompts from the current page and legal actions. |
| `webshop_projection` | Parses `<think>`/`<action>`, preserves search queries, and canonicalizes click actions. |
| Reward adapter | Marks success when a terminal task score meets `success_threshold`. The default threshold and binary success reward are both `1`. |

The default goal splits follow the `verl-agent` behavior:

- `test` evaluation: goal indices `[0, 500)`.
- `validation`/`val`/`eval`: goal indices `[500, 1500)`.
- Training: goal indices `[train_start, goal_count)`, with `train_start=1500` by default.

## Why a separate Python 3.10 environment is recommended

The local WebShop runtime relies on a legacy dependency stack:

| Dependency | Recommended version |
| --- | --- |
| Python | `3.10` |
| Java | OpenJDK `11` |
| Gym | `0.24.0` |
| Pyserini | `0.17.0` |
| spaCy | `3.7.2` |
| Flask | `2.1.2` |
| BeautifulSoup | `4.11.1` |

These packages can conflict with newer components such as the Gym version in AlphaApollo's default Python 3.12 environment. Create a dedicated `alphaapollo-webshop` environment and run the entire AlphaApollo process inside it. Ray workers inherit the driver's Python environment; switching only the workers to another Conda environment is not supported by this integration.

When using `backend: service`, the local AlphaApollo process does not import Pyserini, spaCy, or Gym 0.24, so the default Python 3.12 environment can still be used.

## Installing the local backend

The commands below assume that the current directory is the AlphaApollo repository root.

### 1. Create a Python 3.10 and Java 11 environment

```bash
conda create -n alphaapollo-webshop python=3.10 -y
conda activate alphaapollo-webshop
conda install -c conda-forge openjdk=11 -y
```

Verify Python and the JVM:

```bash
python --version
java -version
echo "$JAVA_HOME"
```

If Conda did not set `JAVA_HOME`, set it for the current shell:

```bash
export JAVA_HOME="$CONDA_PREFIX"
export PATH="$JAVA_HOME/bin:$PATH"
```

### 2. Install pinned verl and the AlphaApollo WebShop extra

```bash
git submodule update --init --recursive
pip install -e third_party/verl --no-deps
pip install -e '.[webshop]'
```

Do not run `pip install verl`. AlphaApollo uses the pinned `third_party/verl` submodule.

For GPU training in this environment, also install the PyTorch/CUDA and vLLM or SGLang stack described by the root `INSTALL.md` and the selected rollout backend. Run the smoke test in this guide again after installing the GPU stack.

### 3. Install spaCy models

The text environment must be able to load `en_core_web_sm`. Upstream utilities also use `en_core_web_lg`, so installing both is recommended:

```bash
python -m spacy download en_core_web_sm
python -m spacy download en_core_web_lg
python -m spacy validate
```

### 4. Download the small dataset and build the Lucene index

The simplest option is the vendored upstream setup script:

```bash
cd third_party/webshop
bash setup.sh -d small
cd ../../../../../
```

`setup.sh` installs the complete upstream requirements, downloads data, installs spaCy models, and builds the search index. It is convenient for a dedicated WebShop environment, but it also reinstalls packages such as PyTorch at the upstream-pinned versions. If the AlphaApollo GPU stack is already configured, use the asset-only procedure below to avoid replacing existing Python packages.

#### Asset-only setup

Run the following commands from the AlphaApollo repository root:

```bash
pip install gdown

APOLLO_REPO_ROOT="$(pwd)"
WEBSHOP_RUNTIME_ROOT="$APOLLO_REPO_ROOT/third_party/webshop"

mkdir -p "$WEBSHOP_RUNTIME_ROOT/data"
gdown 'https://drive.google.com/uc?id=1EgHdxQ_YxqIQlvvq5iKlCrkEKR6-j0Ib' \
  -O "$WEBSHOP_RUNTIME_ROOT/data/items_shuffle_1000.json"
gdown 'https://drive.google.com/uc?id=1IduG0xl544V_A_jv3tHXC0kyFi7PnyBu' \
  -O "$WEBSHOP_RUNTIME_ROOT/data/items_ins_v2_1000.json"
gdown 'https://drive.google.com/uc?id=14Kb5SPBk_jfdLZ_CDBNitW98QLDlKR5O' \
  -O "$WEBSHOP_RUNTIME_ROOT/data/items_human_ins.json"

cd "$WEBSHOP_RUNTIME_ROOT/search_engine"
mkdir -p resources resources_100 resources_1k resources_100k
python convert_product_file_format.py
bash run_indexing.sh
cd "$APOLLO_REPO_ROOT"
```

The current upstream `load_products` implementation reads `items_human_ins.json` even when `human_goals: false`, so all three JSON files are required.

Verify the generated assets:

```bash
WEBSHOP_RUNTIME_ROOT="$(pwd)/third_party/webshop"
test -f "$WEBSHOP_RUNTIME_ROOT/data/items_shuffle_1000.json"
test -f "$WEBSHOP_RUNTIME_ROOT/data/items_ins_v2_1000.json"
test -f "$WEBSHOP_RUNTIME_ROOT/data/items_human_ins.json"
test -f "$WEBSHOP_RUNTIME_ROOT/search_engine/indexes/segments_1"
```

Downloaded data, converted resources, and Lucene indexes are excluded by the vendored `.gitignore`. They must be prepared separately on every machine and are not committed with the source code.

### Validated dataset size

The supported local default uses `use_small: true`, `num_products: null`, the
1,000-product JSON files, and `indexes/`. Explicit `num_products: 100` or `1000`
is also supported when the matching index has been generated.

`use_small: false` is rejected for now. The vendored upstream setup script can
label an index as full while building it from the 1,000-product defaults, which
silently makes most full-data tasks unsearchable. Full mode should only be
re-enabled with an index provenance manifest and a full-data retrieval smoke test.

## AlphaApollo configuration

The repository includes a [local WebShop configuration example](../../../examples/software/webshop/configs/webshop_local.yaml). Merge the following settings into the training configuration:

```yaml
data:
  train_batch_size: 4
  val_batch_size: 4

env:
  env_name: webshop
  seed: 1
  max_steps: 15
  history_length: 2
  rollout:
    n: 4
  resources_per_worker:
    num_cpus: 1
  webshop:
    backend: local
    use_small: true
    observation_mode: text
    eval_split: test
    train_start: 1500
    binary_reward: true
    reward_scale: 1.0
    success_threshold: 1.0
    require_think: true
```

Key settings:

| Setting | Default | Description |
| --- | --- | --- |
| `env.webshop.backend` | `local` | `local`/`ray`/`vendored` select the local backend; `service`/`http`/`remote` select the HTTP backend. |
| `env.webshop.use_small` | `true` | Must remain `true`; unsafe full-index mode is rejected. |
| `env.webshop.file_path` | Automatic | Overrides the product-data path. |
| `env.webshop.attr_path` | Automatic | Overrides the product-attribute path. |
| `env.webshop.human_attr_path` | Vendored data directory | Overrides the human instruction/attribute file. |
| `env.webshop.num_products` | `null` | Accepts `null`, `100`, or `1000` and selects the matching Lucene index. |
| `env.webshop.limit_goals` | `-1` | Local-backend goal cap. Accepts `-1` for all goals or a positive integer. |
| `env.webshop.eval_split` | `test` | Accepts `test` or `validation`/`val`/`eval`. |
| `env.webshop.train_start` | `1500` | First training goal index. Values below `1500` are rejected when validation evaluation is selected, preventing train/eval overlap. |
| `env.max_steps` | `15` | AlphaApollo-side episode limit. |
| `env.webshop.binary_reward` | `true` | Used by both backends. `true` returns `reward_scale × won`; `false` returns the raw simulator reward. |
| `env.webshop.reward_scale` | `1.0` | Non-negative binary reward returned on success. An explicit `0.0` is preserved. |
| `env.webshop.success_threshold` | `1.0` | Terminal task-score threshold in `[0, 1]`, used by both local and service backends. An explicit `0.0` is preserved. |
| `env.webshop.max_observation_chars` | `12000` | Non-negative prompt observation limit. Set `0` to omit the current page observation. |
| `env.webshop.max_history_chars` | `8000` | Non-negative prompt history limit. Set `0` to omit interaction history. |
| `env.webshop.require_think` | `true` | Whether output must include `<think>...</think>`. |
| `env.rollout.n` | Positive integer | Number of rollouts per logical goal. |

The approximate number of local Ray actors is:

```text
data.train_batch_size × env.rollout.n
```

Each actor loads its own product data and search environment. Set both `train_batch_size` and `rollout.n` to `1` for initial debugging, then increase them according to available memory.

## Minimal smoke test

The following script uses AlphaApollo's unified registration, resets WebShop to `goal_idx=0`, and performs one search action:

```bash
export JAVA_HOME="${JAVA_HOME:-$CONDA_PREFIX}"
export PATH="$JAVA_HOME/bin:$PATH"

python - <<'PY'
from omegaconf import OmegaConf

from alphaapollo.learning.environments import make_envs

config = OmegaConf.create({
    "data": {"train_batch_size": 1, "val_batch_size": 1},
    "env": {
        "env_name": "webshop",
        "seed": 17,
        "max_steps": 5,
        "history_length": 0,
        "rollout": {"n": 1},
        "resources_per_worker": {"num_cpus": 1},
        "webshop": {
            "backend": "local",
            "use_small": True,
            "eval_split": "test",
            "train_start": 500,
            "binary_reward": True,
            "reward_scale": 1.0,
            "success_threshold": 1.0,
            "require_think": True,
        },
    },
})

train_env, val_env = make_envs(config)
try:
    observations, infos = val_env.reset(kwargs=[{"goal_idx": 0}])
    _, rewards, dones, step_infos = val_env.step([
        "<think>search for candidate products</think><action>search[shirt]</action>"
    ])
    print("goal count:", val_env.envs.goal_count)
    print("task:", infos[0]["task"])
    print("reset prompt chars:", len(observations["text"][0]))
    print("action valid:", int(step_infos[0]["is_action_valid"]))
    print("clickables:", len(step_infos[0]["available_actions"]["clickables"]))
    print("reward:", float(rewards[0]), "done:", bool(dones[0]))
finally:
    train_env.close()
    val_env.close()
    import ray
    ray.shutdown()
PY
```

When the small environment starts successfully, it prints messages such as `Products loaded` and `Loaded 6910 goals`. The first search normally returns `reward=0`, `done=False`, and a new list of clickable actions.

## Action format

The default prompt expects:

```text
<think>choose the next step from the task and current page</think><action>search[shirt]</action>
```

or:

```text
<think>open a product from the search results</think><action>click[product title]</action>
```

The text inside `click[...]` must appear in the current `available_actions.clickables`. AlphaApollo matches it case-insensitively and restores the environment's canonical text. Query text inside `search[...]` is preserved. Validity is reported separately as `is_response_format_valid` and `is_env_action_valid`; the backward-compatible `is_action_valid` is their conjunction and remains the signal used by the existing format penalty.

## HTTP service backend

If WebShop is already deployed as a separate service, use it from a standard AlphaApollo environment:

```yaml
env:
  env_name: webshop
  max_steps: 15
  webshop:
    backend: service
    endpoint: http://127.0.0.1:18080
    timeout: 60
    eval_split: test
    num_goals: 12087
    binary_reward: true
    reward_scale: 1.0
    success_threshold: 1.0
    require_think: true
```

Both backends define success as `done and task_score >= success_threshold`.
For the service backend, AlphaApollo recomputes and overwrites any remote
`info["won"]` value so transport-specific metadata cannot change the contract.

`binary_reward` changes only the reward returned to the trainer. With the
default `true`, the reward is `reward_scale` on success and `0` otherwise. With
`false`, both backends return the raw WebShop simulator reward and ignore
`reward_scale`; a failed terminal can therefore have a positive partial reward.
Task success and success-rate metrics must use `info["won"]`, never
`reward > 0`. Keep `binary_reward: true` for algorithms that require binary
episode outcomes.

For the service backend, `timeout` must be greater than zero, while
`max_workers` and `num_goals` must be positive integers. Invalid explicit
values raise a configuration error instead of silently falling back to defaults.

The service must implement:

- `POST /sessions`
- `POST /sessions/{session_id}/step`
- `DELETE /sessions/{session_id}`

Use `endpoints` instead of `endpoint` to configure multiple service URLs. AlphaApollo assigns environment instances to them in round-robin order.

## Troubleshooting

### `Local WebShop runtime assets are incomplete`

The error lists the missing product JSON, human attributes, or Lucene index. Prepare the files as described above, or point `file_path`, `attr_path`, and `human_attr_path` to existing data.

### `Can't find model 'en_core_web_sm'`

Install the model in the same Conda environment that runs AlphaApollo:

```bash
python -m spacy download en_core_web_sm
```

### JVM, `jnius`, or Lucene initialization fails

Verify that OpenJDK 11 is active before starting AlphaApollo:

```bash
export JAVA_HOME="$CONDA_PREFIX"
export PATH="$JAVA_HOME/bin:$PATH"
java -version
```

Also ensure that the Lucene index was built with a compatible Pyserini and Java environment.

### Gym 0.24 deprecation warnings appear

These warnings come from the legacy Gym API used by upstream WebShop. They do not indicate a startup failure if product loading, reset, and step complete afterward. Do not upgrade Gym independently in the WebShop environment; doing so requires adapting the upstream environment API as well.

### The driver imports successfully, but Ray actors cannot import dependencies

Make sure the shell that starts training has activated `alphaapollo-webshop`. Ray actors inherit the driver's interpreter and environment variables; do not start Ray from another Conda environment.

### Memory usage is too high

Every actor owns a WebShop environment. Reduce `data.train_batch_size` or `env.rollout.n`, keep `use_small: true`, and validate one actor before increasing parallelism.

### The index does not match `num_products`

`num_products: null` uses `search_engine/indexes/`; `100` uses `indexes_100/`; `1000` uses `indexes_1k/`. The configuration must match an index directory generated from the same product files.
