# FlashInfer: one pipeline, three agents

`run.py` selects Direct, Diana Pi, or Apollo+Pi from a configuration. All three
use `pipeline.run_chain` for round progression, candidate freezing, evidence and
scoring order. A chain starts its next round immediately after its own score.

```sh
python run.py configs/direct.yaml --deployment /path/to/native-settings.json --task /path/to/task.json --output /path/to/new-chain
python run.py configs/pi.yaml --deployment /path/to/native-settings.json --task /path/to/task.json --output /path/to/new-chain
python run.py configs/apollo.yaml --deployment /path/to/native-settings.json --task /path/to/task.json --output /path/to/new-chain
```

Deployment settings override template settings and are recorded in the manifest.
Supply the frozen task's `task_id`, `problem` and `metadata`. The templates are
not host launchers: use the existing operator-owned generation sandbox, keyless
relay and isolated evaluation queue. Keep credentials and results outside source.

- `agents/direct.py`: native Diana Direct, one generation per round, full history.
- `agents/pi.py`: native Diana Pi bridge, fresh conversation and retained code.
- `agents/apollo.py`: Apollo Pi runtime, explicit skills and NCU; the old experiment
  template uses `reuse_session: false` and the full-history Proposer/Tuner prompt.
- `tools/ncu/`: profiling requests, MCP, workers and Python API report analysis.
- `skills/`: pinned upstream skill checkout verification and loading.
- `prompts/`: unchanged official Proposer/Tuner templates and formatting.
- `evaluation_queue/`: existing qpool allocation, official scoring and reference cache.
- `analysis/`, `correctness_audit/`: plots, tables and supplemental checks.

Legacy runner imports and CLIs forward to the same pipeline. Existing task-grid
and deployment helpers remain available. Their old paths are compatibility entry
points, not separate evolution loops. The framework-level Workflow integration
example is documented in [LEGACY_WORKFLOW.md](LEGACY_WORKFLOW.md).

This refactor does not update frozen remote experiments, model settings, numerical
tolerances, timing, prompts, or native runtime packages. It does not resume the
abandoned persistent-session experiment. The three native backends retain their
own generation budgets, feedback schemas and artifact layouts.

## Deployment and validation

The pipeline preserves the native backend settings. The operator supplies the
CPU sandbox, credential-free model relay, and independent GPU scoring queue.
For Diana Pi, forward requests through `agents.pi_transport.prepare` with
`transport_sampling` and the configured seed; this preserves the provider
fields used by the original experiment. Pi SDK/bridge paths can be supplied
with `pi_bin`, `bridge_directory`, and `bubblewrap_bin`.

Server-only validation artifacts are outside this source directory, under the
experiment root's `evidence/` and `live/`. The isolated smoke uses one RMSNorm
task for two rounds per backend, not a rerun of the previous comparison.

## Optional Jev selection

`apollo_kda/jev.py` retains the upstream opt-in selection interface. It chooses
fresh or retained conversations and calls the same `agents.apollo.run(config)`
entry point. Selection alone does not launch generation; `--execute` is required.
Without a prompt profile, a fresh follow-up includes the task, previous candidate,
and feedback. With the official profile, its existing full-history prompt remains
unchanged. See [Jev configuration](apollo_kda/JEV.md).

The Apollo example sets `tokenize_timeout_s: 120`, matching the existing FlashInfer
deployment. This bounds token counting, not model generation or evaluation. Native
callers that omit it retain Pi's default; no shared runtime default is changed.

## Optional history windows and retained sessions

The fresh-session Pi and Apollo adapters also retain main's opt-in
`history_window`: recent attempts and the best correct candidate are included in
the prompt, while every attempt is still generated, evaluated, and recorded.
Omitting the option retains full history. See [multi-round behavior](MULTIROUND.md).

Retained Pi conversations live outside the editable workspace and require the
operator sandbox to expose their explicit session directory. Invocation audit
files do not replace the retained conversation. See the
[legacy runtime deployment notes](LEGACY_WORKFLOW.md) for the storage contract.
