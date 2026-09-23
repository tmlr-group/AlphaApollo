# Live ALE-Bench context audit

This audit addresses the first/later Agent-context examples in roadmap #540.
It runs the native ALE-Bench Workflow with real Codex and the official judge.
It is one representative task, not the full baseline evaluation requested by
the roadmap. The executed base is PR #552 commit
`2f3908d1d05b61e810f5d4eb33fed2300fa5c9b8`; the corrected run adds the resume
sandbox fix described below.

Both runs use `ahc027`, Codex CLI 0.151.0, the provider-confirmed model
`gpt-5.6-sol`, ALE-Bench 1.6.1 at
`f7d927906dc1dcd860ee086e4560d576438b1354`, the official C++20/202301 judge,
two public rounds of five Lite cases, two judge workers, and one terminal
private-lite evaluation of the retained public champion. No reasoning-effort
override was supplied. Apollo professional tool grants are empty; native Codex
workspace tools remain available.

## A real continuation defect

The unmodified PR head retained the full task, public feedback, conversation,
and working directory. However, Codex CLI 0.151.0 changed execution permissions
from `workspace-write` to `read-only` when the adapter issued:

```text
codex exec resume <same-thread-id> - --json ...
```

The second Agent attempted an improvement, encountered a rejected file edit,
and explicitly returned the unchanged champion to preserve response/file
binding. Both public scores were `51,260,336`. The public and private judges
accepted this unchanged program, but this run is evidence of an infrastructure
constraint, not evidence that the model could not improve the algorithm.

The adapter now passes the already-configured sandbox to the parent `exec`
command on every continuation:

```text
codex exec -s workspace-write resume <same-thread-id> - --json ...
```

The CLI's parent command accepts `-s`; the `resume` subcommand does not expose
its own `-s` option. Recorded provider turn policies confirm that this change
retains `workspace-write` in the second round. The configured policy is also
preserved for read-only sessions; the fix does not change the sandbox default.

## What was captured

A local audit launcher recorded each CLI argument vector, working directory,
and exact stdin before forwarding it unchanged to the existing Codex binary.
The native Workflow independently checkpointed every Agent and Verifier step.
The provider's persisted conversation supplied the resolved model, turn sandbox
policies, user-message hashes, context-window reporting, and compaction events.

The two actual user messages matched the corresponding captured CLI input.
The second Agent read `last_evaluation.json`, `evaluation_history.json`, prior
source, and the retained champion from the shared workspace. Those file reads
are additional context channels; the rendered prompt is not the entire model
input. Codex also supplied its own instructions, native tools, plugin catalogue,
and environment context. The recipe granted no Apollo professional Math tools.

The actual task statement occupies 11,165 characters. It and the public JSON
metadata were repeated without shortening. The second prompt included the
first official public feedback verbatim. Role instructions were prepended only
to the first CLI input, while the second invocation resumed the same thread.

The first and second Agent IDs end in `propose:iteration-1` and
`revise:iteration-1`: these are per-step counters, not duplicated global rounds.
Public evaluations have distinct optimization rounds 1 and 2.

The corrected run's captured context is:

| Observation | First Agent call | Second Agent call |
| --- | --- | --- |
| Rendered `AgentTask.prompt`, characters | 18,534 | 19,464 |
| Actual CLI stdin, characters | 19,275, including role instructions | 19,464 |
| Full public statement and metadata | Present | Repeated exactly |
| Public feedback | None yet | First evaluation copied verbatim |
| Conversation | Creates thread | Resumes the identical thread |
| Role instructions in new CLI input | Prepended | Already retained in the conversation |
| Recorded execution policy | `workspace-write` | `workspace-write` |
| Working directory | Task/branch workspace | Identical workspace |
| Recorded Agent output truncation | False | False |

The actual later prompt contains this excerpt (ellipses mark omitted text,
not a change to the executed input):

```text
The official public judge evaluated the previous solution.

Official task statement:
... [the complete 11,165-character official statement] ...

Public-only official metadata and assets:
... [the same public JSON metadata as the first prompt] ...

ALE-Bench public evaluation round 1:
Judge: ACCEPTED; accepted 5/5 cases.
...
Current official raw score: 51075064.
This candidate is the new retained champion.
Inspect last_evaluation.json, evaluation_history.json, solution.cpp,
best_solution.cpp, and history/. ...
```

The corrected run's public score decreased from `51,075,064` to `45,859,207`
(lower is better), with 5/5 accepted cases in each round. The second candidate
has a different source digest and becomes the retained champion. This verifies
that the iteration can actually modify and evaluate code. The two runs start
from independently generated programs, so their score difference is not a
controlled estimate of performance improvement attributable to the fix.

The fixed run completed as `20260918T032722311359Z`. `finish` selected the second
Agent's candidate, evaluated it once on the private-lite split, and returned
**200/200 accepted**, performance 1045, rank 643. No Agent step followed the
private result. The retained source equals `history/round-02.cpp`.

The two Agent calls used 208.06 seconds, eight native tool calls, 284,633 input
tokens (245,248 cached), and 8,510 output tokens. Token counts aggregate the
model's internal tool turns; they are not a single context-window size. No
price-based monetary cost was supplied by this ChatGPT-login run. The compact
machine-readable record is [summary.json](summary.json); complete prompts,
trajectories, versioned sources, and judge outputs were retained as local run
evidence rather than added to the product repository.

## Code and validation

- `alphaapollo/workflows/executor.py::_agent_task` and `_render_template`
  assemble the public task and latest feedback.
- `examples/math/ale_bench/workflow_iterative.yaml` selects prompt components.
- `ExternalAgentRuntime._session_for_task` and `_prepare_workspaces` retain
  the branch's session and working directory.
- `CodexSession.argv` supplies the configured sandbox before `resume`.
- `AleBenchFeedbackVerifier` retains public source/history/champion and binds
  the final request to the retained Agent result.

The new continuation assertions failed on the old command for all three
configured sandbox modes. After the fix, the complete Codex adapter tests and
ALE feedback tests reported **41 passed, 1 skipped** on A800. The skipped test
is the existing opt-in live arithmetic smoke; the live benchmark audit here was
run separately. Ruff lint and format checks passed on copies matching the
normalized local files. Windows collection requires the unavailable Unix
`resource` module, so Linux is the test authority for this change.

Full-suite model evaluation, long-context stress, other harnesses, and model
performance comparisons are outside this bounded audit. Neither run emitted a
compaction event; this does not establish what a provider retains after its
context window fills.
