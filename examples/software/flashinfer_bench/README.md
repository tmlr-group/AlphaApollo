# FlashInfer: one pipeline, three configurations

Direct, Pi and Apollo share the round loop: generate a candidate, freeze its
source, submit it to the evaluator, then use the feedback for the next round.
Each chain advances independently.

```text
configs/     Direct, Pi and Apollo settings; pinned Pi installation
pipeline/    Shared loop, backend adapters and official prompt templates
tools/       NCU profiling and isolated evaluation workers
skills/      Pinned upstream skills
workflow/    Optional Jev selection and Apollo Workflow integration
```

```sh
python run.py configs/direct.yaml --deployment /path/to/settings.json --task /path/to/task.json --output /path/to/new-chain
python run.py configs/pi.yaml --deployment /path/to/settings.json --task /path/to/task.json --output /path/to/new-chain
python run.py configs/apollo.yaml --deployment /path/to/settings.json --task /path/to/task.json --output /path/to/new-chain
```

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

For Apollo, install `configs/pi-runtime/models.example.json` as `models.json`
in the sandbox's `PI_CODING_AGENT_DIR`. Its provider name must match
`settings.provider` (`flashinfer` in the templates). Set the endpoint and key
for the operator's relay; the solver sandbox must not receive upstream credentials.
An empty Pi home does not inherit provider definitions from the host.

Optional [Jev selection](workflow/README.md) calls the same Apollo adapter.
The [Workflow integration](workflow/DEPLOYMENT.md) uses `configs/iterative.yaml`.
See [evaluation workers](tools/evaluation/README.md) for queue deployment.

The previous `direct_pipeline`, `diana_pipeline` and `apollo_kda` entry points
have been removed. New deployments use `run.py`; generation subprocess imports
use `flashinfer_bench.pipeline.direct_generate`. Existing frozen experiment
checkouts and results are not migrated in place.
