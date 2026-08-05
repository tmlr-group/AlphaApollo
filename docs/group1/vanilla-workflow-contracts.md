# VanillaWorkflow shared contracts — sign-off draft

Status: draft for three-owner sign-off. Nothing here is frozen yet.
Scope: the contracts the three #154 modules build against for the two-day
VanillaWorkflow slice. Branch `reasoning/vanilla-workflow` off `main`.

This document exists so Module 2 (Environment) and Module 3 (Tool Execution) can
build in parallel against a stable seam instead of waiting on Module 1. Each
contract below is already implemented as concrete protocol code on the branch; the
ask is to confirm the shapes, not to invent them. Once the three owners agree, the
persisted types move into `alphaapollo/schema/` (a frozen-contract change, done
with schema-owner review and regenerated snapshots) and the rest stay in their
owning module.

## The layering these contracts hold up

```
Workflow (VanillaWorkflow)            Module 1 — Jinbo
        │  builds AgentTask, reads AgentResult / WorkflowResult
        ▼
AgentRuntime (protocol)               Module 1 — Jinbo (seam)
        │  AlphaApolloAgentRuntime drives the loop
        ▼
Environment (Env: init/step/close)    Module 2 — Xiao
        │  parses tags, returns observations + tool records
        ▼
ToolExecutor (execute)                Module 3 — Weikai
```

VanillaWorkflow never parses `<python_code>` / `<tool_response>` and never sees
ground truth. The Environment owns the tag protocol and episode state. The
ToolExecutor owns execution and sandboxing.

## 1. AgentRuntime — Module 1 (Jinbo) owns; the seam every runtime implements

`alphaapollo/reasoning/runtimes/agent_runtime.py`

```python
class AgentRuntime(Protocol):
    def run(self, task: AgentTask) -> AgentResult: ...
```

Records (frozen dataclasses, in-process, mirroring the execution layer):

- `AgentTask(system: str, prompt: str, metadata: Mapping)` — the GT-free work for
  one role invocation. `system` is the role instruction; `prompt` is the problem
  or the candidate to audit.
- `AgentResult(final_text, turns: tuple[AgentTurn], termination_reason, usage)` —
  `termination_reason ∈ {"final", "max_turns"}` (a backend failure propagates as an
  exception and is recorded as a typed-failure run by the batch layer, not as an
  `AgentResult`); `.tool_calls` / `.tool_failures` are derived.
- `AgentTurn(index, model_input, model_output, tool: ToolExchange | None, usage)` —
  one replayable model turn; `model_input` is the full ordered message list.
- `ToolExchange(request, response, ok, error)` — one tool round-trip, JSON-safe.
- `TokenUsage(prompt_tokens, completion_tokens)` — additive; zero means unknown.

Invariants a runtime must preserve: no tag parsing, no ground truth, no
certification. External runtimes (Codex/pi) implement this same `run` later and
are out of two-day scope.

Sign-off ask: confirm `run(AgentTask) -> AgentResult` and the five record shapes.

## 2. Environment — Module 2 (Xiao) owns; reuse the existing `Env`

`alphaapollo/common/environment/base.py` already defines the seam:

```python
class Env(Generic[ObsType, ActType]):
    def init(self, *args, **kwargs) -> tuple[ObsType, dict]: ...
    def step(self, action: ActType) -> EnvStepOutput: ...   # observations/reward/done/metadata
    def close(self) -> None: ...
```

`AlphaApolloAgentRuntime` drives it with these semantics (the `ENV_CONTRACT`
string in `agent_runtime.py` is the authoritative spec):

- `init(system, prompt)` starts one episode.
- `step(action_text)` consumes one model turn's raw output. If it contains a tool
  call: parse it, execute it, set `observations` to the tool-response text,
  `done=False`, and record the canonical request/response under
  `metadata["tool_request"]` / `metadata["tool_response"]` (and
  `metadata["tool_error"]` on a parse/policy rejection). If it contains no tool
  call: `done=True`, the action is the final answer.
- A no-tool Environment always returns `done=True` on the first step.
- Solver and Verifier get separate Environment instances and workspace state.

The branch ships two reference implementations (`runtimes/environments.py`:
`TextEnvironment`, `PythonToolEnvironment`) that satisfy this so the slice runs
today; Module 2 replaces them with the production Environment, no change to the
runtime or workflow.

Open question for Xiao and Chentao: the issue text names the method `reset`, but
the committed `Env` uses `init` (it deliberately avoids a Gym-style `reset`). The
code is currently authoritative — confirm we standardize on `init`.

Sign-off ask: confirm the `step` metadata keys and the done/observation semantics
above, and that Module 2 targets the existing `Env` (init/step/close).

## 3. ToolExecutor — Module 3 (Weikai) owns; reuse the existing seam

`alphaapollo/common/execution/protocols.py` already defines it:

```python
class ToolExecutor(Protocol):
    def execute(self, request: ToolRequest, context: ExecutionContext) -> ToolResponse: ...
```

The Environment calls this; no separate tool adapter is needed because the caller
already speaks the shared protocol. `ingress.normalize` already turns a
`<python_code>` block into `ToolRequest(tool_id=INTERNAL_PYTHON_TOOL_ID, ...)`.

Gap to close for the live run: the M2 `ExecutionRuntime` currently implements
`bash` only; the internal Python tool returns `tool_not_implemented`. The
two-day `python_code` condition needs one Python path
(`Environment → ToolGateway → ToolRequest → Preflight → ExecutionRuntime →
Sandbox`), which can be as small as writing the code to a file and running it via
the existing bash path. Offline, `FakeToolExecutor` stands in with no sandbox.

Sign-off ask: confirm the Environment depends on `ToolExecutor.execute` (not a new
adapter), and that Module 3 provides the Python execution path behind it.

## 4. WorkflowResult — Module 1 (Jinbo) owns; what Learning/batch consume

`alphaapollo/reasoning/workflows/result.py`

`WorkflowResult(session_id, condition, final_answer, final_solution, verdict,
verifier_passed, rounds, termination_reason, usage, solver_tool_calls,
verifier_tool_calls, solver_tool_failures, verifier_tool_failures,
trajectory_location, config_digest)` plus `to_json()`.

Correctness is deliberately absent — the workflow never sees gold; the batch
runner scores `final_answer` out of band.

Sign-off ask: confirm the field set is sufficient for the Learning/Evolving
read-back.

## 5. WorkflowConfig — Module 1 (Jinbo) owns; the versioned run description

`alphaapollo/reasoning/workflows/config.py`

Versioned (`version: 1`), fail-loud on unknown version/key/backend/condition.
Blocks: `kind`, `max_rounds`, `output_dir`, `solver`/`verifier` (`RoleConfig`:
backend, model, base_url, temperature, max_tokens, max_turns, system_prompt),
`tools` (per-role tool grants + `max_tool_calls`), `evaluation` (dataset,
conditions, k, seed_base, limit, concurrency). The condition (`no_tool` /
`python_code`) selects the tool grants, so both conditions read one config.
Example: `examples/reasoning/vanilla_aime.yaml`.

Sign-off ask: confirm the config shape (this is what the CLI and batch runner
parse).

## Trajectory contract — reuse the Schema bus

VanillaWorkflow persists to the existing `TrajectoryStore` using `TrajectoryEvent`
records. Event types it emits, in order: `ProblemUnderstood`,
`HypothesisCreated`, `VerifierPassed`/`VerifierFailed`, `ToolCalled`/`ToolFailed`
(per tool turn), `SolutionPackaged`. Candidates and reports are offloaded as
content-addressed blobs; the trajectory carries refs, not gold. Learning/Evolving
read this back without importing reasoning internals.

Sign-off ask: confirm this event set covers the Learning read-back for the slice.

## What sign-off unblocks

- Module 2 (Xiao): build the production Environment against §2.
- Module 3 (Weikai): provide the Python `ToolExecutor` path in §3.
- Module 1 (Jinbo): move the persisted types (§1 records, §4 result, §5 config,
  trajectory payload shapes) into `alphaapollo/schema/` with snapshot regen, then
  wire Step 2 (real Env + real tool path → live AIME smoke → the 1,920-run matrix).
