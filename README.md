# AlphaApollo v3

AlphaApollo v3 is a reasoning and evaluation framework built around one idea:
a run is a *configuration*, not a script. You prepare a dataset into a stable
on-disk build, point a composed YAML config at it, and execute it through a
single entry point. Prepared data keeps the gold answer on a private side that
the model never sees; scoring joins it back only after execution has finished.

This is a working repository, not a release. Package-level `README.md` files are
the authoritative documentation for each component — this page is the map and
the quickstart, and it links out rather than restating them.

## Install

Requires Python >= 3.10.

```bash
python -m pip install -e .          # core: hydra-core, omegaconf, pydantic, numpy, pyyaml
python -m pip install -e ".[api]"   # OpenAI-compatible model transport
python -m pip install -e ".[data]"  # dataset preparation (datasets, pyarrow)
python -m pip install -e ".[dev]"   # tests and lint
```

The core install has no eager torch, Ray, verl, vLLM, or SGLang dependency.
Other extras declared in `pyproject.toml`: `mcp`, `test`, `learning`, `math`,
`data-parquet`, `environments`, `search-retriever`, `sokoban`.

### Environment facts you will hit immediately

**No `ensurepip` on the shared GPU hosts.** On `a800` and `a100-1`, the system
`python3` ships without `ensurepip`, so `python3 -m venv` cannot work there
until a sysadmin installs `python3-venv`. Use the `~/miniconda3` interpreter
already present on both machines instead. The `installation.sh` helper checks
for this and stops with a usable message rather than leaving a half-made venv
(landing in PR #239 — not on `main` yet).

**SOCKS proxy.** If your shell exports a SOCKS proxy (`ALL_PROXY=socks5h://...`),
the OpenAI client's `httpx` transport needs the SOCKS extra or every model call
fails at connection setup:

```bash
python -m pip install "httpx[socks]"
```

**Hugging Face mirror.** Where `huggingface.co` is unreachable, dataset
preparation needs a mirror endpoint:

```bash
export HF_ENDPOINT=https://hf-mirror.com
```

Note that `examples/aime/_aime26_common.sh` deliberately *unsets* inherited
proxies when the endpoint is local, and leaves them intact when
`ALPHAAPOLLO_BASE_URL` names a remote service — so the SOCKS extra matters
exactly in the remote-endpoint case.

## Quickstart

Build the prepared AIME 2026 dataset, then run the no-tool baseline over one
problem against an OpenAI-compatible server.

```bash
# 1. Prepare data. Writes data/aime2026_30/v1/{public,private}/ + manifest.json
python -m alphaapollo.data_preprocess.prepare_aime \
  --data-source MathArena/aime_2026 \
  --dataset-name aime2026_30 \
  --output-root data

# 2. Run one problem through the vanilla solver-and-verifier workflow.
ALPHAAPOLLO_BASE_URL=http://127.0.0.1:8001/v1 \
ALPHAAPOLLO_MODEL=served-model \
OPENAI_API_KEY=EMPTY \
python -m alphaapollo.workflows.main \
  --config examples/aime/configs/aime26_vanilla.yaml \
  --set execution.limit=1
```

Drop `--set execution.limit=1` to run the full 30-problem set. Both
`ALPHAAPOLLO_BASE_URL` and `ALPHAAPOLLO_MODEL` are read by the example config
through OmegaConf env interpolation, so they configure the run without editing
YAML.

`bash examples/aime/run_aime26_vanilla.sh` is a convenience wrapper that does
both steps: it pins the repository root, handles the local-endpoint proxy case,
builds the dataset, and then invokes exactly the command above. It forwards any
extra arguments through, so `--set ...` works on the wrapper too.

## Architecture

```
                         Workflow Orchestration (top layer)
                                       │
                                       ▼
                          AgentRuntime (common protocol)
                                       │
                  ┌────────────────────┴────────────────────┐
                  ▼                                         ▼
   AlphaApolloAgentRuntime                   ExternalAgentRuntime (Codex/pi)
              │                              │              │           │
              └──────────────┬───────────────┘              │           │
                             ▼                              ▼           ▼
                     Environment (required for       Agent-native    Optional MCP/
                     AlphaApollo runtime; optional       Tools       runtime bridge
                       for external runtime)                            │
                                 │                                      │
                                 └──────────────────┬───────────────────┘
                                                    ▼
                             AlphaApollo Tool Executor / Sandbox
                                        (lower layer)
```

Top layer is `alphaapollo/workflows/`; the `AgentRuntime` ABC and both
implementations are `alphaapollo/reasoning/runtime/`, with one module per vendor
under `runtime/external/agents/` and the tool-serving bridge under
`runtime/external/bridge/`. The Environment contract and the executor and
sandbox backends at the bottom are `alphaapollo/common/environment/` and
`alphaapollo/common/execution/`.

## Package layout

```text
alphaapollo/
├── common/          # shared primitives: generation, environment, execution, grader, prompts, trajectory, artifacts
├── reasoning/       # runtime/ (batched model-to-Environment loop) and verification/
├── workflows/       # the run entry point: config, data, executor, scoring, report
├── data_preprocess/ # prepare_aime.py, prepare_custom_data.py, core.py, io.py
├── learning/        # optional verl-facing training runtime (see status below)
└── configs/         # packaged Hydra config groups
```

Each of these has its own `README.md`, and they are current — read them rather
than this file for detail:

| Package | Covers |
| --- | --- |
| [`alphaapollo/common/README.md`](alphaapollo/common/README.md) | ownership boundaries and the module map, including which files are stable import facades |
| [`alphaapollo/reasoning/README.md`](alphaapollo/reasoning/README.md) | the runtime/verification split and the external-agent vendor registry |
| [`alphaapollo/workflows/README.md`](alphaapollo/workflows/README.md) | the run pipeline, reserved config fields, and the example invocations |
| [`alphaapollo/data_preprocess/README.md`](alphaapollo/data_preprocess/README.md) | both preparers, every flag, the output layout, and refused flag combinations |
| [`alphaapollo/learning/README.md`](alphaapollo/learning/README.md) | the training runtime's scope and provenance |
| [`examples/README.md`](examples/README.md) | what each example directory is for |

## Configuration

`alphaapollo/configs/workflow.yaml` is the packaged Hydra composition root. It
selects one option from each config group:

```yaml
defaults:
  - preset@workflow: vanilla_reasoning
  - dataset: default
  - runtime@runtimes.solver: alphaapollo
  - runtime@runtimes.verifier_runtime: alphaapollo_verifier
  - verifier@verifiers.verifier: agent
  - environment: default
  - _self_
```

The groups available on disk are `dataset/`, `environment/` (`default`, `none`),
`preset/` (`vanilla_reasoning`, `vanilla_ensemble`), `runtime/` (`alphaapollo`,
`alphaapollo_verifier`, `external`), and `verifier/` (`agent`).

A runnable config inherits that root and overrides only what differs — its
dataset, model, tools, scoring, and output directory. Composition is resolved
before strict `RunConfig` validation. Standalone JSON/YAML recipes are also
accepted by `--config`.

`python -m alphaapollo.workflows.main` accepts `--config` (required), `--set`
for dotted-path overrides, `--workdir`, `--no-resume`, `--quiet`, `--shard I/N`,
and `--reverse`.

### Runnable recipes

`examples/aime/` holds the recipes the repository's own tests exercise. The
three AIME 2026 configs differ only in what the solver may use:

| Config | Tools |
| --- | --- |
| `examples/aime/configs/aime26_vanilla.yaml` | none |
| `examples/aime/configs/aime26_tool.yaml` | internal `<python_code>` text protocol |
| `examples/aime/configs/aime26_cli.yaml` | `bash`, via standard OpenAI tool calls |

The `cli` variant requires an endpoint that exposes OpenAI-compatible tool calls
with the model's matching tool-call parser. `examples/aime/configs/external_*.yaml`
are single-problem smoke recipes for the external agent runtimes (Claude Code,
Codex, and a fake stand-in).

## Data pipeline

Two preparers share one build pipeline in `data_preprocess/core.py` and produce
the same layout:

- `python -m alphaapollo.data_preprocess.prepare_aime` — AIME row conventions
  compiled in. Enforces an integer answer in `[0, 999]`, sets
  `answer_type="integer"` and `grader_id="integer_answer"`.
- `python -m alphaapollo.data_preprocess.prepare_custom_data` — knows nothing
  about your data. You state `--question-key`, `--answer-key`, `--id-key`,
  `--metadata-keys`, and `--grader-id`.

Both take a Hub repo id or a local `.parquet` / `.jsonl` / `.json` path via
`--data-source`. Output is **Parquet by default**; `--format jsonl` and
`--format json` are supported. A build lands under `$ALPHAAPOLLO_DATA_DIR` (or
`~/.alphaapollo/data_preprocess`) unless `--output-root` says otherwise:

```text
aime2026_30/v1/
├── public/train.parquet     # model-visible inputs only
├── private/train.parquet    # gold answer, grader config, provenance
└── manifest.json            # source revision, build fingerprint, row counts, digests
```

The public/private split is the point: `workflows/executor.py` sees only public
`WorkflowInput` values, and private gold is joined by the scoring layer only
after `run_workflow()` returns. Existing outputs are reused when the manifest's
build fingerprint matches; `--if-exists refresh` rebuilds, `--if-exists error`
fails if the directory exists.

## Scoring

`alphaapollo/common/grader/` holds policy-free answer normalization and
deterministic grading. Every prepared row carries a `grader_id` on its private
side naming the grader an evaluation run should score it with. Registered ids
are `exact_match`, `integer_answer`, and `math_expression` — the last is
registered lazily because it needs the optional `math` extra (sympy). Nothing
validates the id at preparation time, so a typo surfaces only when a run tries
to grade.

## Learning

`alphaapollo/learning/` is **partially built and not part of the quickstart.**
It contains a migrated verl-facing training runtime — adapters, on-policy
rollout and reward attribution, an off-policy SFT entry, environment managers,
and text-optimization scaffolding — but algorithm implementations are
deliberately excluded from this base and land in separate PRs
(`off_policy/algorithms/template.py` is a template, not an algorithm). Treat it
as a seam under construction; see
[`alphaapollo/learning/README.md`](alphaapollo/learning/README.md) for scope.

## Tests

```bash
python -m pip install -e ".[dev]"
python -m pytest
```

## License

Apache License 2.0 — see [`LICENSE`](LICENSE) and [`Notice.txt`](Notice.txt).
