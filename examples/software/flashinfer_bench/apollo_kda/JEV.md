# Jev selection for the KDA loop

`jev.py` is an opt-in adapter from Apollo's Jev decision bridge to this example's
existing single-solver KDA loop. It exposes exactly two choices: keep the Pi
conversation across rounds, or start fresh conversations while retaining the
workspace and supplying the previous frozen source and public feedback.

The model, prompts, two pinned skills, NCU tools, evaluator, timing protocol,
round count and per-round turn cap come from the operator's KDA configuration.
Jev cannot change them. This first menu does not introduce reviewer roles,
additional generation branches, adaptive round counts or history-window changes.
Its decision is made once before the first solver round. There is no implicit
fallback, retry or repeated sampling until a preferred option appears.

## Select without starting the experiment

Use Apollo with the Jev bridge from [#757](https://github.com/tmlr-group/AlphaApollo/pull/757),
Node.js 18+, and an existing KDA configuration. The branch backports that bridge
from `671a7bdb9b807998472f6a7b1aa46645c4106146`, originally authored by X1angyuLu.
It does not fork the graph compiler or alter the decision protocol.

From the repository root:

```sh
python examples/software/flashinfer_bench/apollo_kda/jev.py /private/kda.json \
  --model YOUR_DEPLOYED_JEV_MODEL \
  --endpoint http://YOUR_HOST:8000/v1/systemone \
  --output /private/runs/jev-selection-001
```

The endpoint must support the System One protocol. Supply its credential through
`JEV_API_KEY` if required. Selection uses a real decision-model request but does
not launch Pi, NCU or GPU scoring. The endpoint receives the public statement,
menu descriptions and constraints; task IDs and evaluation metadata remain local.

Relative KDA file/directory paths resolve against the caller's working directory,
as in `run_one.py`, and are saved as absolute paths. A bare `pi_cli` command keeps
its PATH lookup; a path-valued command is made absolute. The adapter freezes the
task file and writes policy output below the new evidence directory. Other KDA
settings retain their meaning, including workspace and audit roots. Those roots
and the run ID must belong to the operator's new experiment.

## Execute through KDA

Add `--execute` to the same command, with a new output directory, after the normal
KDA model, isolation, skills, profiling and evaluation-worker preflight. This
calls `run_one.run()` with the admitted selection. It uses `session.make_runtime()`
and the original evaluation queue; it does not replace either implementation.

The exported `selection/run.yaml` describes the single-solver control selection.
It is **not a standalone KDA launcher**: the outer revision loop, skill mounting,
NCU composition and official evaluation remain owned by this adapter and the KDA
runner. Do not execute that YAML through the generic Workflow CLI to reproduce
the experiment. The adapter rejects any returned Workflow that differs from its
fixed contract except for the declared conversation choice.

`history_window` is rejected by this two-choice menu. Such a configuration would
need a separate menu with a compatible fresh-session-only contract. The existing
direct KDA launcher remains available for other operator-owned configurations.

## Evidence and failure behavior

Every invocation requires a new output directory:

- `source-config.json`, `task.json`: frozen local inputs. These can contain private
  deployment settings and must not be published or mounted into the agent sandbox.
- `public-task.jsonl`, `manifest.json`: public task projection and finite menu.
- `selection/`: original Jev requests/responses, usage, choice trace, YAML and status.
- `kda-config.json`, `receipt.json`: applied configuration, task/YAML/config hashes,
  conversation choice and unchanged round/turn allowances.
- `status.json`: `prepared` after selection, `completed` only after the requested
  KDA run completes, or `failed` with its stage and error type.
- `policy/`: unchanged KDA per-round source, trajectory, evaluation and status files.

The top-level directory is created privately. The Jev credential is not written
to evidence. Configurations may contain other credentials, so the whole evidence
directory remains operator-private. Missing provider usage stays null; do not
treat it as zero cost. Selection latency and usage remain separate from policy
cost and must be included in any later end-to-end comparison.

Invalid fixed configurations fail before a model request. Invalid, stale or
model-mismatched responses and uncertain timeouts preserve available evidence and
stop before KDA execution. Failed policy/evaluator work is retained and propagated;
it does not trigger another decision or a successful-looking fallback.

## CPU checks

The [2026-11-25 validation record](JEV_VALIDATION.md) identifies the tested source,
environment, commands and remaining runtime checks.

```sh
python -m pytest -q examples/software/flashinfer_bench/apollo_kda/test_jev.py
```

These checks run the real compiler, native admission, adapter and KDA round loop.
Model decisions and scorer responses are explicitly constructed fixtures; a local
HTTP server also exercises the actual CLI transport. The tests cover both choices,
unchanged policy settings, pinned-skill/NCU argument plumbing, source/feedback
inheritance, evidence hashes, failure cleanup and rejection paths. They require
permission to bind a loopback port. They do not establish live model effectiveness,
Pi execution, GPU correctness, profiling compatibility or kernel performance.
