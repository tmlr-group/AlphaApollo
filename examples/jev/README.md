# Jev selects an Apollo workflow

Run from the repository root with Apollo installed and Node.js 18+ available.

```sh
python -m alphaapollo.workflows.decisions \
  --manifest tests/fixtures/workflow_decisions/manifest.json \
  --task tests/fixtures/workflow_decisions/task.json \
  --endpoint http://127.0.0.1:8000/v1/systemone \
  --output runs/jev-example \
  --execute
```

The endpoint is the full System One URL. Set `JEV_API_KEY` if authentication is
required. The manifest's `model` must match the deployed decision model. Its host
runtimes currently use Apollo's local fake backend. Replace those backend/model
bindings with the deployed policy service for model experiments. Role grants
remain independent. Without `--execute`, the command saves and validates the YAML.

### Binding a selection to a benchmark task

Supply `{"id": "official-task-id", "problem": "Public statement"}` as
`--task` to bind a decision log to that task. A selection-only run works
without the prepared dataset. Its `status.json` records the supplied `task_id`
and the SHA-256 of the exported `run.yaml` bytes in `run_yaml_sha256`. A
benchmark runner can use this pair to check which settings to apply to an
official task. The generated YAML still names the manifest's dataset, so the
runner must select the matching row when that dataset contains several tasks.

With `--execute`, a supplied ID must match a row in the prepared dataset and
the public statement must match its text exactly. Apollo passes that row,
including the dataset's configured public metadata, to the policy. This mode
accepts public datasets without private task-payload sidecars. Jev receives
the public problem, choice history and menu instructions. The row ID and
dataset metadata stay local. A task containing only `problem` still runs
independently of the dataset using its text-derived ID.

For ALE, freeze the selection first and use the official benchmark runner
to supply task assets and perform judging. The
[Apollo + Pi recipe](../math/ale_bench/config_apollo_pi.yaml) uses
`reuse_workspace: true` and `reuse_session: true`. Menus can also keep the
workspace and start a fresh Pi conversation each round. In that branch, give
the solver the public task and feedback when starting the new conversation.

The menu has 252 reachable workflow configurations, covering drafting passes,
writer/editor roles, independent per-role Python grants, optional review,
conditional revision and its candidate source, and whole-workflow replication
and voting. Each request contains the public task, constraints and prior choices.
Single-option operations are applied automatically. Menus start with empty roles,
steps and edges. Define different finite menus using the same operation format
to expose other deployments and settings.

An option's `ops` applies local configuration operations in order:

- `role`, `step`, `edge` append their `value` records.
- `entry_step`, `output_step`, `ensemble` assign graph settings.
- `candidate_from` and `input_template` assign `value` to a named `step`.
- `environment` and `memory` replace those resource records with `value`;
  `memory: null` disables memory.
- `runtime` and `verifier` assign a resource `value` under its `id`.

For example an environment choice can apply
`{"op":"environment","value":{"type":"text_only"}}`.
Each branch has its own cloned resources, so selecting a resource on one branch
cannot change another branch. Final composition validates all role references
and the environment/tool/memory constraints. A menu with any invalid leaf is
rejected before it is exposed to the decision model. The bridge checks every leaf before
making the first decision request, up to 4,096 leaves per menu.
Use integers in the JSON bridge's exact range, from `-(2^53 - 1)` through
`2^53 - 1`, for seeds and other integer fields. The bridge rejects larger
integers before sending a decision request.

The Python runner calls the same JavaScript bridge and graph compiler used by the
exhaustively checked prototype. These assets ship in the Python package. The native
Apollo parser, composition validator and local admission remain authoritative
before execution. This command accepts exactly one public task, one execution
sample, and no private scoring configuration. Task execution receives the exact
public problem shown to Jev.

Each invocation requires a new output directory and preserves the manifest,
public task, numbered requests and raw responses, decision log, applied trace,
per-call wall time and provider usage, generated `run.yaml`, and stage status.
Missing provider usage is stored as null. The export resolves dataset paths,
official benchmark input paths and the math memory adapter's initial program
relative to the manifest, so reopening `run.yaml` from its evidence directory
uses the same inputs. Policy output goes under the evidence directory's `policy/`.
The CLI reads the decision API key from the environment. It sends that key
only to the configured endpoint and omits it from decision evidence. The
host manifest is archived verbatim, so keep policy credentials outside it.

Timeouts, invalid/stale/model-mismatched choices and native validation errors stop
before policy execution. Requests are sent once. A failed request can have reached
the server, so inspect preserved evidence before starting a new run. Existing
evidence is never overwritten. A valid configuration can still fail during policy
execution, including all-abstention voting; its artifacts and failed policy status
are retained.
