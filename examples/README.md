# Examples

Grouped by who runs them, not by file type.

## `standalone_domains/`

The four frozen ordinary-task acceptance recipes use installed Apollo/Core only:
Math, public chemistry, a custom MuJoCo scene and executable software repair.
[Explicit offline provisioning and copy-outside-checkout instructions](standalone_domains/README.md)
bind the candidate, model/tools, one-attempt budgets and real outcomes. They are
separate from the benchmark/evaluation examples below.

## `aime/`

The AIME reasoning and evaluation path: build a prepared dataset, run a Workflow
over it, score it out of band. This is the path the repository's own tests
exercise and the one to start from.

```bash
python -m pip install -e ".[data]"
bash examples/math/aime/run_aime26_vanilla.sh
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
`external_codex_terra_memory_smoke.yaml` additionally enables verifier-aware
working memory and records exact writes and recalls in `workflow-memory.jsonl`;
see `docs/archive/design/reasoning-memory.md`.

## `robotics/`

The robotics evaluation path: the shared evaluator driving the in-process
LIBERO simulator against the pinned official OpenPI policy server, either
calling the policy directly or through an AlphaApollo Agent limited to
`vla_act` and `finish`. The two run leaves live under
`examples/robotics/configs/runs/`.

```bash
python -m alphaapollo.workflows.main \
  --config examples/robotics/configs/runs/libero_openpi_pi05_direct.yaml
```

The superseded demo recipes that drove the simulator through
`environment.options.providers` have been removed. The RoboCasa Backend and
data preparer have since been reintegrated on the current robotics contracts
(#418; pins and protocol in
`alphaapollo/data_preprocess/robotics/UPSTREAM.md`) — no RoboCasa run leaf
ships yet, pending snapshot regeneration and the runtime follow-up. The
robotics tools, provider adapters, and the LIBERO, remote, fake, and RoboCasa
Backends remain. `examples/robotics/README.md` documents the current run
leaves, OpenPI policy server, and SAM3 perception services.

## `math/`

Four iterative algorithm-design Workflows run Codex against stateful,
programmatic Verifiers: 3D Steiner tree, robot routing, non-obtuse mesh repair,
and flexible job-shop scheduling. Each recipe uses the native Workflow runner,
retains the same per-input workspace across rounds, saves standard trajectories,
and can publish replay data to the unified examples.basic.replay.

The same directory also contains lazy, single-submission adapters for all 136
HorizonMath tasks, 40 ALE-Bench tasks, and 154 AlgoTune tasks. They load tasks
from separately obtained official sources and map official evaluation output to
the native `WorkflowInput`, `Verifier`, and `VerificationResult` contracts; no
upstream task suite or heavyweight evaluator dependency is vendored.

```bash
python -m pip install -e ".[math-demo]"
python -m examples.math.main steiner --validate-only --no-publish
```

See `examples/math/README.md` for iterative task names, benchmark interfaces,
live-run commands, output artifacts, and the boundary between generic Workflow
support and task code.

## Environment tasks

Environment examples follow the same task-owned layout as `aime/`: configuration,
data preparation, launchers, and task-specific support code stay together under
the task that runs them. The environment YAML files are fragments to merge into
an on-policy training configuration. Each task also owns a `configs/train.yaml`
recipe and `run_<task>.sh` launcher that compose its fragment with AlphaApollo's
shared on-policy defaults.

Each launcher lists the common experiment controls near the top: model and data,
batch sizes, token lengths, optimizer/KL settings, rollout engine and memory,
Environment parallelism, logging, and training duration. Edit those defaults or
set the corresponding `AA_*` environment variables. Arguments after the script
are forwarded to Hydra last and therefore take precedence.

For example, this runs a short one-GPU WebShop debug recipe without editing the
script:

```bash
AA_MODEL_PATH=/path/to/model \
AA_TRAIN_FILES=/path/to/train.parquet \
AA_VAL_FILES=/path/to/validation.parquet \
AA_TRAIN_BATCH_SIZE=1 \
AA_VAL_BATCH_SIZE=1 \
AA_GROUP_SIZE=1 \
AA_N_GPUS_PER_NODE=1 \
AA_TOTAL_TRAINING_STEPS=2 \
bash examples/software/webshop/run_webshop.sh \
  actor_rollout_ref.rollout.gpu_memory_utilization=0.4
```

Use `--cfg job` to inspect a fully composed recipe without starting training.
Search additionally requires `run_retrieval_server.sh`; each task's environment
guide documents its optional dependencies and data preparation.

### `circle_packing/`

The OpenEvolve-compatible program-evaluation task includes a candidate image,
a valid seed program, and a direct registry-backed runner. It is a single-step
scientific-code Environment rather than a legacy vector training backend. See
`circle_packing/README.md` for the Podman build and evaluation commands.

The four entrypoints are:

```bash
bash examples/software/alfworld/run_alfworld.sh
bash examples/basic/search/run_search.sh
bash examples/software/sokoban/run_sokoban.sh
bash examples/software/webshop/run_webshop.sh
```

### `alfworld/`

`configs/alfworld.yaml` is the AlphaApollo environment fragment;
`configs/alfworld_textworld.yaml` configures the underlying `AlfredTWEnv` and
uses `$ALFWORLD_DATA` for portable dataset and logic paths. See
`docs/guides/environments/alfworld.md` for installation and a one-step smoke test.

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
suite. See `docs/guides/environments/search.md` for the complete procedure.

### `sokoban/`

`configs/sokoban.yaml` is the compact 6x6 text-grid environment fragment. See
`docs/guides/environments/sokoban.md` for the optional dependency and rollout setup.

### `webshop/`

`configs/webshop_local.yaml` selects the vendored local WebShop backend and its
small validated dataset mode. See `docs/guides/environments/webshop.md` for asset and
index preparation.
