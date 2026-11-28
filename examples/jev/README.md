# Jev selects an Apollo workflow

A Jev decision model walks a finite menu of workflow configurations for one
public task. Apollo compiles and validates the chosen configuration, saves it as
`run.yaml` and, with `--execute`, runs it.

## Run

From the repository root, with Apollo installed and Node.js 18+ available:

```sh
python -m alphaapollo.workflows.decisions \
  --manifest tests/fixtures/workflow_decisions/manifest.json \
  --task tests/fixtures/workflow_decisions/task.json \
  --endpoint http://127.0.0.1:8000/v1/systemone \
  --output runs/jev-example \
  --execute
```

Without `--execute`, the command only selects, saves and validates the YAML.

| Option | Meaning |
| --- | --- |
| `--manifest` | Host manifest with the menu, runtimes and dataset (required). Its `model` must match the deployed decision model. |
| `--task` | JSON with `problem` and an optional dataset `id` (required); see [Binding to a benchmark task](#binding-a-selection-to-a-benchmark-task). |
| `--endpoint` | Full URL for the selected protocol (required), e.g. the full System One URL. |
| `--output` | New evidence directory (required). |
| `--protocol` | `systemone` (default) or `openai`. |
| `--api-key-env` | Environment variable holding the decision API key (default `JEV_API_KEY`); set it if the endpoint needs authentication. |
| `--timeout` | Decision request timeout in seconds (default 120). |
| `--execute` | Run the selected workflow after validation. |

The example manifest's host runtimes use Apollo's local fake backend. Replace
those backend/model bindings with the deployed policy service for model
experiments. Role grants remain independent.

## Binding a selection to a benchmark task

Supply `{"id": "official-task-id", "problem": "Public statement"}` as `--task`
to bind a decision log to that task.

- **Selection only.** The prepared dataset is not needed. `status.json` records
  the supplied `task_id` and the SHA-256 of the exported `run.yaml` bytes in
  `run_yaml_sha256`; a benchmark runner can use this pair to check which
  settings to apply to an official task. The YAML still names the manifest's
  dataset, so the runner must select the matching row when that dataset holds
  several tasks.
- **With `--execute`.** The supplied ID must match a row in the prepared dataset
  and the public statement must match its text exactly. Apollo passes that row,
  including the dataset's configured public metadata, to the policy. Public
  datasets without private task-payload sidecars are accepted.
- **Without `id`.** A task containing only `problem` runs independently of the
  dataset under its text-derived ID.

Jev receives the public problem, choice history and menu instructions; the row
ID and dataset metadata stay local.

For ALE, freeze the selection first and use the official benchmark runner to
supply task assets and perform judging. The
[Apollo + Pi recipe](../math/ale_bench/config_apollo_pi.yaml) uses
`reuse_workspace: true` and `reuse_session: true`. Menus can also keep the
workspace and start a fresh Pi conversation each round; in that branch, give
the solver the public task and feedback when starting the new conversation.

## The menu

The example menu has 252 reachable workflow configurations covering drafting
passes, writer/editor roles, independent per-role Python grants, optional
review, conditional revision and its candidate source, and whole-workflow
replication and voting.

- Each request contains the public task, constraints and prior choices.
- Single-option operations are applied automatically.
- Menus start with empty roles, steps and edges. Define other finite menus with
  the same operation format to expose other deployments and settings.

An option's `ops` apply local configuration operations in order:

| Operation | Effect |
| --- | --- |
| `role`, `step`, `edge` | Append their `value` records. |
| `entry_step`, `output_step`, `ensemble` | Assign graph settings. |
| `candidate_from`, `input_template` | Assign `value` to a named `step`. |
| `environment`, `memory` | Replace that resource record with `value`; `memory: null` disables memory. |
| `runtime`, `verifier` | Assign a resource `value` under its `id`. |

For example, an environment choice can apply
`{"op":"environment","value":{"type":"text_only"}}`.

Validation rules:

- Each branch has its own cloned resources, so a resource choice on one branch
  cannot change another.
- Final composition validates all role references and the
  environment/tool/memory constraints.
- The bridge checks every leaf (up to 4,096 per menu) before the first decision
  request; a menu with any invalid leaf is rejected before the decision model
  sees it.
- Seeds and other integer fields must lie within the JSON bridge's exact range,
  `-(2^53 - 1)` through `2^53 - 1`; larger integers are rejected before any
  decision request.

The Python runner calls the same JavaScript bridge and graph compiler as the
exhaustively checked prototype; these assets ship in the Python package. The
native Apollo parser, composition validator and local admission remain
authoritative before execution. The command accepts exactly one public task, one
execution sample and no private scoring configuration. Task execution receives
the exact public problem shown to Jev.

## Evidence

Each invocation requires a new output directory and preserves the manifest,
public task, numbered requests and raw responses, decision log, applied trace,
per-call wall time and provider usage, generated `run.yaml`, and stage status.

- Missing provider usage is stored as null.
- Dataset paths, official benchmark input paths and the math memory adapter's
  initial program resolve relative to the manifest, so reopening `run.yaml` from
  its evidence directory uses the same inputs.
- Policy output goes under the evidence directory's `policy/`.
- The decision API key is read from the environment, sent only to the
  configured endpoint and omitted from decision evidence. The host manifest is
  archived verbatim, so keep policy credentials out of it.

## Failure behavior

- Timeouts, invalid, stale or model-mismatched choices and native validation
  errors stop before policy execution.
- Requests are sent once. A failed request may still have reached the server,
  so inspect the preserved evidence before starting a new run.
- Existing evidence is never overwritten.
- A valid configuration can still fail during policy execution, including
  all-abstention voting; its artifacts and failed policy status are retained.
