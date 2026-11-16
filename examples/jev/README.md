# Jev selects an Apollo workflow

Run from the repository root with Apollo installed and Node.js 18+ available.

```sh
python -m alphaapollo.workflows.decisions \
  --manifest examples/jev/manifest.json \
  --task examples/jev/task.json \
  --endpoint http://127.0.0.1:8000/v1/systemone \
  --output runs/jev-example \
  --execute
```

The endpoint is the full System One URL. Set `JEV_API_KEY` if authentication is
required. The manifest's `model` must match the deployed decision model. Its host
runtimes currently use Apollo's local fake backend. Replace those backend/model
bindings with the deployed policy service for model experiments. Role grants
remain independent. Without `--execute`, the command saves and validates the YAML.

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

The Python runner calls the same JavaScript bridge and graph compiler used by the
exhaustively checked prototype. These assets ship in the Python package. The native
Apollo parser, composition validator and local admission remain authoritative
before execution. This command accepts exactly one public task, one execution
sample, and no private scoring configuration. Task execution receives the exact
public problem shown to Jev.

Each invocation requires a new output directory and preserves the manifest,
public task, numbered requests and raw responses, decision log, applied trace,
per-call wall time and provider usage, generated `run.yaml`, and stage status.
Missing provider usage is stored as null. Dataset paths are resolved relative to
the manifest; policy output is placed under the evidence directory's `policy/`.
API keys are read from the environment and excluded from decision evidence.

Timeouts, invalid/stale/model-mismatched choices and native validation errors stop
before policy execution. Requests are sent once. A failed request can have reached
the server, so inspect preserved evidence before starting a new run. Existing
evidence is never overwritten. A valid configuration can still fail during policy
execution, including all-abstention voting; its artifacts and failed policy status
are retained.
