# AlphaApollo v3

Development and contributions follow [DEVELOPMENT.md](DEVELOPMENT.md), with
[local validation commands](docs/development/validation.md) and the
repository's [development skills guide](SKILLS.md).

AlphaApollo v3 is a research harness for **verified reasoning under a fixed
compute budget**. The question it is built around is not "can a model produce an
answer" but "how many answers can we *confirm* are right, for a budget fixed in
advance."

That objective is stated exactly:

> **Maximize verified solves under a fixed compute budget.** Given a fixed
> compute budget `B`, solve as many problems *correctly* — verifier-confirmed —
> as possible.

The budget is a hard constraint; the verifier-confirmed solve count is the
objective. Deliberately *not* the objective: tokens per second, number of agents,
number of branches, raw model calls, or cost minimization. Cost is measured so
the constraint can be enforced, never as the thing to drive down.

That is the target the design aims at. This repository is an early
implementation of it, and the two halves are not the same size yet —
[Status](#status) is the honest inventory of which parts exist today. Everything
below describes what is in this tree; where something is a goal, it says so.

## The ideas this is built on

**Verifier-first, not answer-first.** Models generate candidates; verifiers
decide what counts as progress. This is structural here, not rhetorical: a
verifier step is a first-class node in the workflow graph, its verdict picks the
outgoing transition (finalize vs. revise), and in the ensemble preset a branch
whose verdict is not `pass` is excluded from the vote.

**Passing is not certifying.** The two are separate states, and the gap between
them is enforced in code. `VerificationResult.certified` requires all of: a
`pass` verdict, `trust_level >= 2`, `false_positive_risk == 0`, and a witness.
`__post_init__` raises on any other combination, so an optimistic verifier
cannot quietly mint trust. An LLM judge is structurally incapable of certifying.

**Witness-oriented generation.** A claim worth trusting should leave behind
something checkable. Certification requires a witness that is bound to the
candidate it came from — results carry a `candidate_sha256`, and batch
validation re-derives the request fingerprint and rejects a certified result
whose witness no longer matches. Evidence that has drifted from its claim fails
closed.

**Cheap filters before expensive truth.** The intended ordering is LLM critique,
then executable checks, then formal verification. Both ends exist in this tree —
an LLM judge and a Lean 4 kernel checker, behind one batch interface — but the
cascade that escalates between them does not. See [Status](#status).

**Program-first, not chat-first.** A run is a *configuration*, not a script. You
prepare a dataset into a stable on-disk build, point a composed YAML config at
it, and execute it through a single entry point. Nothing about a run is
expressed as imperative glue you have to re-read to know what happened.

**Gold answers are structurally out of reach.** Prepared data keeps the gold
answer on a private side the model never sees; `workflows/executor.py` is handed
only public `WorkflowInput` values, and scoring joins the private side back in
only after execution has returned. Leakage is prevented by the shape of the
pipeline rather than by discipline.

## Status

This is a working repository, not a release. Package-level `README.md` files are
the authoritative documentation for each component; this page is the map, the
quickstart, and the honest summary.

| Capability | State |
| --- | --- |
| Config-composed runs over prepared datasets, resumable per cell | Works |
| Deterministic grading, aggregate JSON/Markdown reports, paired significance test between the tool and no-tool arms | Works |
| An LLM-judge verifier wired end to end, steering control flow and ensemble vote eligibility | Works |
| A Lean 4 kernel checker implemented against the same batch contract | Implemented, not reachable from the packaged config group |
| Certification (`pass` + `trust_level >= 2` + zero false-positive risk + witness) | Invariant enforced; **no configured run can currently produce it** |
| Verifier verdicts reaching the per-problem scored rows | **Not working today** — see [Verification](#verification) |
| A compute budget enforced as a constraint over a run | Not implemented. Compute is bounded by static per-run caps |
| Adaptive allocation: branch scheduling, progress estimation, marginal-value spend | Not implemented — goal |
| Training / learning runtime | Partially built — see [Learning](#learning) |

The last three rows are the largest gap between the design target and the code.
There is no budget allocator, no branch scheduler, and no progress estimator in
the evaluation path; total compute is a static product of problems, samples,
ensemble replicas, turn caps, and token caps, fixed before the run starts.
Notably, the `vanilla_ensemble` preset is a fixed-N majority vote with no early
stopping — that is, it is the blind best-of-N *baseline* the design intends to
beat, not an implementation of adaptive scaling.

## Install

Requires Python >= 3.10. Select and verify the approved private provider wheel
paths described in [INSTALL.md](INSTALL.md) before resolving editable extras.
The base profile needs only Core; data/development profiles add their owners.

```bash
python -m pip install --force-reinstall --no-deps "$CORE_WHEEL"
python -m pip install -e .          # core: hydra-core, omegaconf, pydantic, numpy, pyyaml
python -m pip install -e ".[api]"   # OpenAI-compatible model transport
python -m pip install --force-reinstall --no-deps "$DIANA_WHEEL"
python -m pip install -e ".[data]"  # dataset preparation (datasets, pyarrow)
python -m pip install --force-reinstall --no-deps "$CLI_WHEEL" "$GUI_WHEEL" "$HEBE_WHEEL"
python -m pip install -e ".[dev]"   # shared test tools and lint; domain extras are separate
```

The core install has no eager torch, Ray, verl, vLLM, or SGLang dependency.
Other extras declared in `pyproject.toml`: `mcp`, `test`, `learning`, `math`,
`data-parquet`, `environments`, `search-retriever`, `sokoban`.
[`INSTALL.md`](INSTALL.md) covers CPU validation, separate domain environments,
and the pinned verl submodule. For [`install/setup.sh`](install/setup.sh), see
its current validation boundary in the installation guide.

### Environment notes

**`python3 -m venv` is not always available.** Some Linux distributions ship
`python3` without `ensurepip`, so creating a virtualenv fails until the
`python3-venv` system package is installed — on Debian and Ubuntu that is
`apt install python3-venv`, which needs administrator rights.
`install/setup.sh` checks for this up front and stops with an actionable message
rather than leaving a half-made virtualenv behind. If you cannot install system
packages, any self-contained Python >= 3.10 distribution that bundles pip works
instead.

**Scripts invoke `python`, not `python3`.** The shipped run scripts call bare
`python`, so run them with your environment activated. A system that only
provides `python3` on `PATH` will not resolve them.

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

Note that `examples/math/aime/_aime26_common.sh` deliberately *unsets* inherited
proxies when the endpoint is loopback, and leaves them intact when
`ALPHAAPOLLO_BASE_URL` names a remote service — so the SOCKS extra matters
exactly in the remote-endpoint case.

## Ordinary standalone tasks

The [four installed recipes](examples/basic/standalone_domains/README.md) exercise Math,
public chemistry, a caller-owned MuJoCo scene and executable software repair with
Apollo and Core only. They use explicit ordinary inputs, not benchmark datasets.
Their versioned measured scope and remaining final/server gates are recorded in
[the implementation ledger](docs/refactor/652/README.md).

## Quickstart

Build the prepared AIME 2026 dataset, then run the no-tool baseline over one
problem against an OpenAI-compatible server.

```bash
# 1. Prepare data. Writes data/aime2026_30/v1/{public,private}/ + manifest.json
python -m alphacore_cli.evaluation.data_prepare_aime \
  --data-source MathArena/aime_2026 \
  --dataset-name aime2026_30 \
  --output-root data

# 2. Run one problem through the vanilla solver-and-verifier workflow.
ALPHAAPOLLO_BASE_URL=http://127.0.0.1:8001/v1 \
ALPHAAPOLLO_MODEL=your-served-model \
OPENAI_API_KEY=EMPTY \
python -m alphaapollo.workflows.main \
  --config examples/math/aime/configs/aime26_vanilla.yaml \
  --set execution.limit=1
```

`ALPHAAPOLLO_BASE_URL` and `ALPHAAPOLLO_MODEL` are read by the example config
through OmegaConf env interpolation, so they point the run at any
OpenAI-compatible endpoint — local or remote — without editing YAML. Set them to
whatever serves your model; the values above assume a server on loopback port
8001. Drop `--set execution.limit=1` to run the full 30-problem set.

`bash examples/math/aime/run_aime26_vanilla.sh` is a convenience wrapper that does
both steps: it pins the repository root, handles the loopback-endpoint proxy
case, builds the dataset, and then invokes exactly the command above. It forwards
any extra arguments through, so `--set ...` works on the wrapper too.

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

Task and conversation state is owned by `alphaapollo/task_service/`; Workflow
orchestration and resource composition live in `workflows/` and `workflows/setup/`.
The `AgentRuntime` ABC and implementations are in `reasoning/agents/`, with native
vendor adapters and executable bridges under `agents/external/`. Apollo retains
model projection, tool policy and domain composition. Core owns shared lifecycle,
atomic tool dispatch, sandbox/workspace, generation and storage mechanisms.
Apollo 4.0 removes the historical forwarding namespaces. See the
[current ownership map](docs/architecture/layout.md) and
[breaking migration guide](docs/migrations/canonical-only-4.0.md).

## Package layout

```text
alphaapollo/
├── task_service/    # tasks, conversations, approvals, progress and recovery
├── workflows/       # graph execution, setup/, and application memory policy
├── reasoning/       # agents/, generic search, verification and selection
├── domains/         # ordinary Math, Bio, robotics and executable software repair
├── records/         # trajectory, Workflow results and checkpoint persistence
├── integrations/    # explicit optional Diana/Hebe composition and schemas
├── tool_execution/  # Apollo tool grants, sessions and environment bindings
├── prompts/         # packaged role and environment templates
└── configs/         # packaged Hydra composition groups
```

The component guides describe the current implementation owners:

| Package | Covers |
| --- | --- |
| [Implementation layout](docs/architecture/layout.md) | canonical ownership and removed Python namespaces |
| [`alphaapollo/reasoning/README.md`](alphaapollo/reasoning/README.md) | the agents/verification split and the external-agent vendor registry |
| [`alphaapollo/workflows/README.md`](alphaapollo/workflows/README.md) | the run pipeline, reserved config fields, and the example invocations |
| [Diana dataset preparation](https://github.com/tmlr-group/AlphaDiana/tree/main/alphadiana/data_preprocess) | dataset preparation, flags and output layout |
| [Hebe](https://github.com/tmlr-group/AlphaHebe) | improvement and training ownership |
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

The groups available on disk are `dataset/` (`default`), `environment/`
(`default`, `none`), `preset/` (`vanilla_reasoning`, `vanilla_ensemble`,
`python_code_reasoning`, `bash_reasoning`), `runtime/` (`alphaapollo`,
`alphaapollo_verifier`, `external`), and `verifier/` (`agent`).

A runnable config inherits that root and overrides only what differs — its
dataset, model, tools, scoring, and output directory. Composition is resolved
before strict `RunConfig` validation. Standalone JSON/YAML recipes are also
accepted by `--config`.

`python -m alphaapollo.workflows.main` accepts `--config` (required), `--set`
for dotted-path overrides (repeatable), `--workdir`, `--no-resume`, `--quiet`,
`--shard I/N` (zero-based `I`), and `--reverse`. In repeated runs, `--shard`
assigns cells using their canonical order and `--reverse` processes the
selected cells tail-first. Flag abbreviations are disabled, so spell each one out.

What actually bounds the compute a run spends: `execution.samples` (seeds per
problem), `execution.limit` (problems), `execution.concurrency` (workers, not a
spend cap), the preset's `ensemble.replicas` and per-transition
`max_iterations`, and per-runtime `sampling.max_tokens`, `max_turns`, and
backend timeout and retry counts. These are static caps chosen up front, not a
budget the runtime allocates.

A repeated run with `--shard I/N` and more than one shard keeps its
partial JSON and Markdown reports under `<workdir>/<condition>/shards/I-of-N/`.
Shards with no cells return successfully without writing report files.
To summarize the full matrix, run without `--shard` in the same working
directory. Resume reuses valid per-cell results by default.

### Experimental robotics prompt layers

Robotics Agent and supported public Workflow recipes can explicitly opt in to
[versioned L0–L5 prompt layers](docs/domains/robotics/layered-prompts.md): a generic
loop, a public robot card, original task requirements and budgets, descriptions
from actual tool schemas, named on-demand skills, and advisory execution feedback.
The default is off; missing facts stay `UNKNOWN`. L4 additionally requires the
explicit `read_robotics_skill` tool grant. All actions and reads share the original
episode budget, including across Workflow stages. RoboDojo's native evaluation
panel still accepts only Direct or single-Agent recipes, not Workflow graphs.
CPU checks cover integration and compatibility, not task-performance gains.

### Runnable recipes

`examples/math/aime/` holds the recipes the repository's own tests exercise. The
three AIME 2026 configs differ only in what the solver may use, and in the
solver role prompts that say so — a tool grant alone does not reach the model's
instructions:

| Config | Tools |
| --- | --- |
| `examples/math/aime/configs/aime26_vanilla.yaml` | none |
| `examples/math/aime/configs/aime26_tool.yaml` | internal `<python_code>` text protocol |
| `examples/math/aime/configs/aime26_cli.yaml` | `bash`, via standard OpenAI tool calls |

The `cli` variant requires an endpoint that exposes OpenAI-compatible tool calls
with the model's matching tool-call parser. `examples/math/aime/configs/external_*.yaml`
are single-problem smoke recipes for the external agent runtimes (Claude Code,
Codex, and a fake stand-in).

## Data pipeline

The preparers share one build pipeline in `data_preprocess/core.py` and produce
the same layout:

- `python -m alphacore_cli.evaluation.data_prepare_aime` — AIME row conventions
  compiled in. Enforces an integer answer in `[0, 999]`, sets
  `answer_type="integer"` and `grader_id="integer_answer"`.
- `python -m alphacore_cli.evaluation.data_prepare_custom_data` — knows nothing
  about your data. You state `--question-key`, `--answer-key`, `--id-key`,
  `--metadata-keys`, and `--grader-id`.

Both take a Hub repo id or a local `.parquet` / `.jsonl` / `.json` path
via `--data-source`. Output is **Parquet by default**; `--format jsonl` and
`--format json` are supported. A build lands under `$ALPHAAPOLLO_DATA_DIR` (or
`~/.alphadiana/data_preprocess`) unless `--output-root` says otherwise:

```text
aime2026_30/v1/
├── public/train.parquet     # model-visible inputs only
├── private/train.parquet    # gold answer, grader config, provenance
└── manifest.json            # source revision, build fingerprint, row counts, digests
```

The public/private split is the point, as described above. Private gold for
ordinary scored evaluation is joined by the scoring layer only after
`run_workflow()` returns. An opt-in Environment-only channel can instead load
`env_payload` from one explicitly selected `private/<split>.<suffix>` file; that
payload stays outside prompts and result metadata. See
`alphaapollo/workflows/README.md` for the split, format, and `direct` envelope
contract. Existing outputs are reused when the manifest's build fingerprint
matches; `--if-exists refresh` rebuilds, `--if-exists error` fails if the
directory exists.

## Scoring

**Correctness is decided by a deterministic grader, not by the verifier.**
`alphaapollo/reasoning/verification/answers/` holds policy-free answer normalization and
deterministic grading. Every prepared row carries a `grader_id` on its private
side naming the grader an evaluation run should score it with. Registered ids
are `exact_match`, `integer_answer`, and `math_expression` — the last is
registered lazily because it needs the optional `math` extra; sympy is imported
only when an expression is actually graded, not when the grader is looked up or
constructed. Nothing validates the id at preparation time, so a typo surfaces
only when a run tries to grade.

An answer that cannot be extracted is recorded as absent rather than wrong, and
counts conservatively. Repeated runs write per-cell trajectories and results plus
an aggregate JSON and Markdown report covering accuracy, `pass@k`, token and
wall-clock totals with an explicit evidence-completeness status, ensemble
consensus, and an exact paired McNemar test when both the `python_code` and
`no_tool` arms are present in the same report.

## Verification

`alphaapollo/reasoning/verification/` provides one batch-first `Verifier`
contract with two implementations: `AgentVerifier`, an LLM judge whose reply is
strictly parsed into `pass` / `fail` / `inconclusive`, and `Lean4Verifier`, which
splices a candidate proof into a trusted theorem template and runs the Lean 4
toolchain in a container sandbox. Results are bound to the candidate they judge
by `candidate_sha256`, and batch validation rejects any result that does not
match its request.

Be precise about what this currently certifies, because the answer is nothing:

- **`AgentVerifier` never certifies, by construction.** It sets no trust level,
  no false-positive risk, and no witness, so the certification invariant cannot
  be satisfied. It is the verifier every packaged config selects.
- **`Lean4Verifier` can certify in principle but not in practice.** It needs a
  witness store that the workflow composition root never supplies, and no
  shipped YAML selects it. No config-driven run can currently emit
  `certified: true`.
- **Verdicts do not reach the per-problem scored rows.** A verdict is only
  carried onto a scored row when the run's final output is the exact candidate
  the verifier judged. Every shipped preset ends with a `finalizer` step that
  re-emits the answer under a new task identity, which deliberately breaks that
  binding — so scored rows record `verdict: inconclusive` and
  `certified: false` regardless of what the verifier said.

The verdict is not lost: it drives control flow (finalize vs. revise), gates
ensemble vote eligibility, and is written in full to the trajectory. But **this
repository does not report verified-solve rates today**, and no number it
produces should be read as one. Reaching the north star metric requires closing
that reporting gap first.

## Learning

Learning algorithms and trainer lifecycle belong to AlphaHebe. Use its canonical
method/backend packages through the separately installed Core CLI. Apollo's
`native_runtime` API remains version 1; `integrations/hebe` owns Apollo artifact
and Workflow composition. The old `alphaapollo.learning` tree is removed.
See the [breaking migration guide](docs/migrations/canonical-only-4.0.md).
Native GPU training and scientific outcomes require their separate acceptance.

## Tests

Follow [CPU development and validation](INSTALL.md#cpu-development-and-validation)
for the Python 3.10/3.13 environment, dependency installation, and check commands.
Learning contracts and real Robotics integration use separate environments;
`.[dev]` alone does not install every optional test dependency.

## License

Apache License 2.0 — see [`LICENSE`](LICENSE) and [`Notice.txt`](Notice.txt).
