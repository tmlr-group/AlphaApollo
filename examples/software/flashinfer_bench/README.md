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
pipeline/    Backend adapters, official prompts and baseline feedback loop
tools/       NCU profiling and pipeline evaluation helpers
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
An empty Pi home does not inherit provider definitions from the host.

Optional [Jev selection](workflow/README.md) calls the same Apollo adapter.
The separate [in-process verifier example](workflow/README.md#deployment--pi-feedback-revisions) uses
`alphaapollo/configs/domains/software/flashinfer_bench/iterative.yaml`; it is not the external-queue experiment entry point.
See [evaluation helpers](tools/evaluation/README.md) for the shared pipeline utilities.

The previous `direct_pipeline`, `diana_pipeline` and `apollo_kda` entry points
have been removed. New deployments use `run.py`; generation subprocess imports
use `flashinfer_bench.pipeline.direct_generate`. Existing frozen experiment
checkouts and results are not migrated in place.
