# FlashInfer: one pipeline, three configurations

`alphaapollo/configs/domains/software/flashinfer_bench/common.yaml` holds experiment
controls and selects prompts; `apollo.yaml` selects the Apollo workflow graph.
`direct.yaml`, `pi.yaml` and `apollo.yaml` select `backend: direct`, `pi` and
`apollo` through Hydra defaults. Pi and Apollo share the base system prompt;
Apollo adds only the skills/NCU instruction. These aligned prompts define a new
experiment configuration; do not relabel historical results.

Direct and Pi use the experiment feedback loop in `pipeline/loop.py`. Apollo
uses its YAML graph with the generic `WorkflowExecutor`. All three generate,
evaluate and revise for the configured number of rounds; each chain advances
independently using its own generation backend.

```text
pipeline/    Backend adapters, prompts, feedback loop and evidence storage
tools/       NCU profiling and a reference evaluation worker
skills/      Pinned upstream skills
workflow/    Apollo Workflow binding and optional Jev selection
```

```sh
python examples/software/flashinfer_bench/run.py alphaapollo/configs/domains/software/flashinfer_bench/direct.yaml --deployment /path/to/settings.json --task /path/to/task.json --output /path/to/new-chain
python examples/software/flashinfer_bench/run.py alphaapollo/configs/domains/software/flashinfer_bench/pi.yaml --deployment /path/to/settings.json --task /path/to/task.json --output /path/to/new-chain
python examples/software/flashinfer_bench/run.py alphaapollo/configs/domains/software/flashinfer_bench/apollo.yaml --deployment /path/to/settings.json --task /path/to/task.json --output /path/to/new-chain
```

Apollo's `workflow` section uses its Workflow DSL; `run.py` binds its solver and
verifier to the selected domain adapter. The adapter keeps the native system
prompt, full-history prompt rendering, candidate snapshots and evaluation queue
protocol. YAML role/template text does not replace these backend prompts.
`finish` records the final judgment without another GPU evaluation; each backend
retains its existing summary/selection behavior. For Apollo with N rounds, configure N - 1
`evaluate → revise` transitions. A budget mismatch is rejected before execution.
Direct retains recovery of completed rounds; Pi and Apollo require new outputs.

Deployment settings override the template and are recorded in the manifest.
Supply the frozen task's `task_id`, `problem` and `metadata`. The operator supplies
the CPU generation sandbox, model relay and independent GPU evaluation queue.
Keep credentials, results, plotting scripts and local tests outside this example.

- Direct uses Diana's native Direct agent.
- Pi uses Diana's native Pi bridge. Its provider adapter is
  `flashinfer_bench.pipeline.pi_transport.prepare_for_config(body, path, settings)`,
  where `settings` is the resolved per-chain configuration. This forwards the
  configured seed instead of assuming seed zero.
- Apollo uses Apollo's Pi runtime with the supplied skills and NCU tools.

The templates preserve each backend's existing budgets and feedback format.
Fresh-session history is complete unless `history_window` is explicitly set;
that option includes recent attempts and the best correct candidate without
reusing scores. Apollo's `tokenize_timeout_s: 120` bounds token counting only.

For Apollo, install `alphaapollo/configs/domains/software/flashinfer_bench/pi-runtime/models.example.json` as `models.json`
in the sandbox's `PI_CODING_AGENT_DIR`. Its provider name must match
`settings.provider` (`flashinfer` in the templates). Set the endpoint and key
for the operator's relay; the solver sandbox must not receive upstream credentials.
Pi 1.5 reads `apiKey` literally unless it is written `${NAME}`/`$NAME` (environment)
or `!command`; a bare variable name is sent as the key and fails with 401.
An empty Pi home does not inherit provider definitions from the host.

## Operator inputs

`run.py` needs a frozen task file, a running evaluator on its queue, the pinned
skills and (for Apollo) an NCU deployment. Without an evaluator the first
evaluation waits indefinitely.

**Task file.** Build the frozen task from the reviewed Diana manifest (see
Diana's FlashInfer benchmark guide), so its metadata matches what the evaluator
checks:

```python
import json
from alphaapollo.domains.software.flashinfer import load_tasks

data = {"dataset_root": ROOT, "manifest_path": MANIFEST, "stage": "full", "language": "triton"}
task = next(t for t in load_tasks(data) if t.task_id == "fused_add_rmsnorm_h2048")
json.dump({"task_id": task.task_id, "problem": task.problem, "metadata": task.metadata},
          open("task.json", "w"))
```

With a Diana release that supports it, `"stage": "selected", "definitions":
[NAME]` loads one eligible definition without reviewing the rest; otherwise use
`full`, which requires every definition to be reviewed.

**Evaluation queue.** `settings.queue_directory` must contain `inbox/` and
`outbox/`, served by exactly one operator-run worker on one evaluation GPU. For
each candidate, the chain writes `inbox/<key>.json` with `request_id`,
`task_id`, `answer` (the frozen `main.py` source), `wall_time_sec`, `metadata`
and the configured `timing_protocol`, `numerical_protocol` and `evidence_encoding`
(`common.yaml` always sends the 3/100/5 timing protocol). It then polls every
three seconds for `outbox/<key>.json`, without a deadline unless
`settings.queue_timeout_s` (a finite positive number of seconds, checked when
`run.py` loads the configuration) is set. A timed-out round fails, but its
request stays in `inbox/` and the worker still evaluates it in digest order.
To recover, keep the worker running and resume: a Direct chain resubmits the
same payload digest and waits for that answer; Pi and Apollo chains need a new
output directory, and the stale request is still scored but not consumed:

```json
{"status": "complete",
 "result": {"correct": true, "score": 1.0, "metadata": {"flashinfer": {}},
            "workspace_file_contents": {"flashinfer/traces.json": "..."}}}
```

`result` is Diana's `FlashInferScorer.score` result for an `AgentResponse`
whose `answer` is the request's `answer`, plus that response's
`workspace_file_contents` (all keys under `flashinfer/`). Any other `status`
stops the chain as blocked. The reference worker implements this contract on
one GPU with Diana's official scorer:

```sh
CUDA_VISIBLE_DEVICES=GPU python examples/software/flashinfer_bench/tools/evaluation/queue_worker.py \
  --queue QUEUE_DIRECTORY --dataset-root ROOT --manifest MANIFEST
```

Pass the same `--stage` (and `--definitions NAME` for `selected`) used to build
the task file; any other binding is answered `blocked`. The worker applies each
request's timing and numerical protocol and a 60-second per-workload timeout
(`--timeout-seconds`) to the official evaluator configuration, checks them
against the configuration the evaluator reports, records them under
`evaluation_policy`, encodes non-finite evidence as strings, and answers
`blocked` rather than scoring under other settings. A candidate the scorer
rejects before evaluation (`candidate_format_error`, not correct, not scorable and
no evaluator configuration in the report) is answered `complete` with
`evaluation_policy.status: not_executed`, so the chain returns that error to the
model. An evaluator exception is answered `blocked` with that exception, as is
any other infrastructure error, including a result that cannot be written. A
lock admits one worker per queue. It does not sandbox candidates or hold a GPU
lease; run it only in an approved isolated environment and record that with
the run.

**NCU.** `settings.ncu_config` names the `tools/ncu/ncu_mcp.py` configuration:
`report_root`, `launcher` (argv ending before the run directory, normally
`tools/ncu/ncu_launcher.py --config LAUNCHER.json`) and `snapshot_candidate`.
The launcher configuration supplies `report_root`, `lease_check` argv,
`sandbox_argv` (with `{run}`; it must write `{run}/report.ncu-rep`),
`memory_bytes`, `timeout_seconds` and `report_analysis_argv` (normally
`tools/ncu/ncu_analysis.py` with `{report}`, `{output}`, the
`ncu-report-skill/helpers` directory and Nsight Compute's `extras/python`).
Run an NCU preflight first; when it reports `ERR_NVGPUCTRPERM`, set
`ncu_config: null` and do not claim NCU-guided results.

**Skills.** `python examples/software/flashinfer_bench/skills/registry.py DIR`
fetches the pinned KernelWiki and ncu-report-skill checkouts that
`settings.skills_directory` must contain.

**Fewer rounds.** `settings.rounds` and the workflow's `evaluate → revise`
`max_iterations` (rounds - 1) must change together; copy `apollo.yaml` and
override both rather than changing only the deployment JSON.

**Diana route.** Diana's `flashinfer_bench` benchmark can score one Apollo
attempt per definition (`agent: apollo`, `stage: selected`,
`prompt_profile: agent_file`; see Diana's `configs/examples/flashinfer_apollo.yaml`
and FlashInfer benchmark guide). Because the dataset snapshot is on the same
host, Diana admits only a solver-only Pi recipe whose agent can reach nothing but
its task directory, and checks this from the loaded recipe: one external Pi
runtime with `candidate_file: main.py`, `tools` from Apollo's workspace tools
(`read`, `bash`, `edit`, `write`, `grep`, `find`, `ls`), a digest-pinned
`workspace_tool_image` (rootless Podman with only the task directory mounted),
`tool_mode: no_builtin`, no host `mcp_servers`, `isolate_discovery: true`, and
`extra_args` limited to `--skill PATH`. The NCU tools need the GPU and host
paths, so this route has no profiling and no feedback loop: Diana scores the
frozen `main.py` once. A session `env` replaces the inherited environment, so
prefer leaving it unset; give Pi its key through `models.json` (`${NAME}` or
`!command`), never the recipe.

Optional [Jev selection](workflow/README.md) calls the same Apollo adapter.
The separate [in-process verifier example](workflow/README.md#deployment--pi-feedback-revisions) uses
`alphaapollo/configs/domains/software/flashinfer_bench/iterative.yaml`; it is not the external-queue experiment entry point.
The operator supplies the external evaluator through `settings.queue_directory`.

The previous `direct_pipeline`, `diana_pipeline` and `apollo_kda` entry points
have been removed. New deployments use `run.py`; generation subprocess imports
use `flashinfer_bench.pipeline.direct_generate`. Existing frozen experiment
checkouts and results are not migrated in place.
