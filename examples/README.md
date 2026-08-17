# Examples

Grouped by who runs them, not by file type.

## `aime/`

The AIME reasoning and evaluation path: build a prepared dataset, run a Workflow
over it, score it out of band. This is the path the repository's own tests
exercise and the one to start from.

```bash
python -m pip install -e ".[data]"
bash examples/aime/run_aime26_vanilla.sh
```

Each `run_aime26_*.sh` sources `aime/_aime26_common.sh`, which is the single
place that pins the repository root, the proxy handling for a local endpoint,
and the prepared build (`MathArena/aime_2026` as `aime2026_30`) the three
configs expect. The scripts may be run from any directory.

Three variants differ in what the solver may use, and in the solver role prompts
that tell it so. A grant alone does not: measured on a live 27B server over
three AIME 2026 problems, `aime26_cli.yaml` offered `bash` on every solver turn
and the model made zero calls, because no packaged role prompt named a tool.

| Config | Tools | Solver prompts |
| --- | --- | --- |
| `aime26_vanilla.yaml` | none | `roles.*` |
| `aime26_tool.yaml` | internal `<python_code>` | `roles.python_code_*` |
| `aime26_cli.yaml` | `bash`, via standard tool calls | `roles.bash_*` |

The topology is one preset shape in all three. Vanilla keeps the packaged
prompts unchanged so it stays the baseline the tool arms are measured against.

`configs/external_*.yaml` are single-problem smoke recipes for the external agent
runtimes (Claude Code, Codex, and a fake stand-in). They reuse one AIME problem
from `data/aime2024_smoke1/` as their fixture, which is why they live here.

## Environment tasks

Environment examples follow the same task-owned layout as `aime/`: configuration,
data preparation, launchers, and task-specific support code stay together under
the task that runs them. The environment YAML files are fragments to merge into
an on-policy training configuration. Each task also owns a `configs/train.yaml`
recipe and `run_<task>.sh` launcher that compose its fragment with AlphaApollo's
shared on-policy defaults.

Set the model and prepared train/validation parquet files, then run a launcher
from any directory. Additional arguments are forwarded to Hydra:

```bash
export AA_MODEL_PATH=/path/to/model
export AA_TRAIN_FILES=/path/to/train.parquet
export AA_VAL_FILES=/path/to/validation.parquet

bash examples/alfworld/run_alfworld.sh
bash examples/search/run_search.sh
bash examples/sokoban/run_sokoban.sh
bash examples/webshop/run_webshop.sh
```

Use `--cfg job` to inspect a fully composed recipe without starting training.
Search additionally requires `run_retrieval_server.sh`; each task's environment
guide documents its optional dependencies and data preparation.

### `alfworld/`

`configs/alfworld.yaml` is the AlphaApollo environment fragment;
`configs/alfworld_textworld.yaml` configures the underlying `AlfredTWEnv` and
uses `$ALFWORLD_DATA` for portable dataset and logic paths. See
`docs/environments/alfworld.md` for installation and a one-step smoke test.

### `search/`

The Search-R1 task keeps its complete external-service recipe together:

- `configs/search.yaml` is the AlphaApollo environment fragment;
- `prepare_search_r1_dataset.py` writes the train/test parquet files and their
  `env_kwargs` records;
- `retriever/download_search_r1.py` prepares the E5 index and Wikipedia corpus;
- `retriever/retrieval_server.py` serves `POST /retrieve`;
- `run_retrieval_server.sh` launches that service from any directory.

The retriever uses optional dependencies from `.[search-retriever]` and large
external data, so its live download/GPU path is not part of the default test
suite. See `docs/environments/search.md` for the complete procedure.

### `sokoban/`

`configs/sokoban.yaml` is the compact 6x6 text-grid environment fragment. See
`docs/environments/sokoban.md` for the optional dependency and rollout setup.

### `webshop/`

`configs/webshop_local.yaml` selects the vendored local WebShop backend and its
small validated dataset mode. See `docs/environments/webshop.md` for asset and
index preparation.
