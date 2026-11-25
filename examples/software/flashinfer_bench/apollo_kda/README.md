# Apollo Pi with upstream KDA skills (experimental)

This independent entry point uses Apollo's ExternalAgentRuntime and PiSession.
It does not modify the Diana Pi pipeline or any running experiment. All additions
are local to the FlashInfer example. Keep experiment artifacts outside the checkout.

`skills.lock.json` records the exact two gitlinks from NVlabs/kda. `skills.py ROOT`
fetches their original trees, including licenses and helper scripts, without editing
SKILL.md. It never installs skills globally. Review upstream scripts before execution.
The upstream hardware scope remains explicit: KernelWiki is Blackwell/Hopper-focused;
ncu-report-skill targets B200. Successful loading is not proof of A100 compatibility.

Pi's explicit `--skill PATH` loading works alongside disabled automatic discovery.
Only the two verified paths are passed. No Humanize dependency is introduced.

## Composition and isolation

`session.make_runtime(config)` composes existing Apollo `ExternalAgentRuntime`
and `PiSession`, with one retained workspace/conversation, explicit sampling,
context and turn limits. Pi retains its standard file/shell tools; the Apollo
Pi MCP extension additionally exposes `ncu_profile` and `ncu_report`. Skills are
explicitly loaded with `--skill` while automatic discovery remains disabled.
No global tool registry, shared runtime or other domain is modified.

`run_one.py CONFIG` consumes an operator-prepared single task (`task_id`,
`problem`, `metadata`), freezes `main.py`, and uses the existing Diana queue
client and feedback classification. By default, revisions continue the same Pi conversation. Set `reuse_session`
to `false` for a new Pi session each round while retaining the workspace. Set
`prompt_profile` to `official-baseline-pi-3x100x5-v1` to reuse the existing
Proposer/Tuner templates and provide prior candidate code and measured feedback. Official scoring remains external. This runner does not
provide a security boundary itself: launch it under the existing outer sandbox
and provide a nested sandboxed Pi executable. The Pi sandbox must exclude
benchmark data, reference solutions, operator credentials and the official
scoring queue. Do not point `pi_cli` at an unrestricted host process.

Prepare task metadata using the scorer's frozen dataset and its sandbox paths
(including `/dataset` for `dataset_root` in the current worker), not the host
location of that dataset. The worker compares the complete frozen binding and
rejects mismatches before evaluating the candidate. Preserve such failures and
use a new scoring request identity after correcting a path mapping; reuse the
exact candidate bytes rather than generating another candidate.

The runtime configuration supplies `run_id`, `rounds`, `model`, `provider`,
`thinking`, `max_turns`, `context_limit`, `sampling`, `system`, `pi_cli`,
`skills_directory`, `audit_directory`, `workspace_root`, `ncu_config`,
`output_directory`, `task_file`, `queue_directory`, and the existing explicit
`timing_protocol`. Optional `environment` overrides belong to the isolated Pi
process. Keep paths and credentials in private deployment configuration.

For fresh sessions without a prompt profile, each revision includes the public
task, previous frozen source, and official feedback. Retained conversations
continue to receive only the new feedback. With the official prompt profile,
`"history_window": 2` enables the same recent-plus-best context policy as the
[Diana pipeline](../diana_pipeline/README.md#multi-round-context-and-stopping).
It requires `"reuse_session": false`; retaining a conversation would preserve
the older messages and defeat the intended bound. The default omits this option
and keeps all history. Each `input.json` records `metadata.history_rounds`.
This experimental option has CPU contract coverage; model quality and latency
need the separate comparison in [MULTIROUND.md](../MULTIROUND.md).

## NCU tools

The MCP server uses the stdio protocol supported by Apollo Pi, with no additional
Python MCP dependency. `ncu_profile(harness_source, question, kernel_name=None)` freezes a standalone
Python profiling harness, then calls an operator-configured launcher. The model
cannot choose launcher commands or GPU identifiers. An optional `kernel_name`
filter is retained in the immutable request for the operator launcher; it must
be passed as an argv value, never interpolated into a shell command. `ncu_report(run_id)` returns
the retained status and a bounded summary. Neither tool returns an official score.

For CPU-only agents, configure `ncu_mcp.py --config FILE` with:

```json
{
  "report_root": "/agent/reports",
  "launcher": ["python3", "/tools/queue_profile.py", "--queue", "/profile-queue"]
}
```

Mount only the diagnostic inbox writable and outbox read-only in the agent.
Run `profile_worker.py CONFIG` outside the agent sandbox. Its configuration has
`queue`, private `report_root`, and `launcher_config`. The latter configures
`ncu_launcher.py` with `report_root`, a `lease_check` argv, `sandbox_argv`,
`memory_bytes` and `timeout_seconds`. `{run}` in the sandbox argv resolves to
one operator-owned attempt directory. Bind that directory at `/output`, run NCU
with output `/output/report`, and run the supplied harness inside the isolated
GPU sandbox. Raw `.ncu-rep` and logs remain in that attempt directory.

The operator must fence an eligible qpool GPU and check that no foreign process
is present before and during profiling. The launcher checks the declared lease
command, enforces a deadline and a reactive process-tree RSS limit, and preserves
OOM, timeout, lost-lease and NCU errors as explicit failures. It does not acquire
cards itself. The guard is not a hard cgroup limit; use a hard cgroup when available.
Profile and officially time candidates in separate processes, never concurrently
on one card. This worker never consumes or rewrites official evaluation jobs.

If a real preflight proves profiling unavailable, worker config may instead
supply `unavailable_evidence` and `unavailable_reason`. The tool returns
`profiling_unavailable`, `stage=operator_preflight` and the evidence hash without
running the candidate. This must not be reported as a successful candidate profile.
An absent worker produces `profiling_queue_timeout`, not zero performance.

## Scope of the first witness

The first test is one RMSNorm task, one generation round and unchanged official
Diana scoring. It tests integration, not evolving effectiveness. Cross-round
conversation support is composed from Apollo's existing implementation, but a
one-round run alone cannot validate the feedback-continuation path. Keep this
new attempt separate from the existing three-task, three-seed experiment.
