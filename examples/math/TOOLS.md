# Using Apollo Math tools from Agent harnesses

This guide is the handoff for harness/evolving integrations. Use the shared
Workflow configuration and public tool IDs; do not construct CGAL, MATLAB,
SageMath, Regina, or Python executors inside a harness.

It fulfills the downstream connectivity handoff in
[Math Roadmap #488](https://github.com/tmlr-group/AlphaApollo/issues/488).

Architecture and capability boundaries are documented in
[`docs/guides/reasoning/math-tools.md`](../../docs/guides/reasoning/math-tools.md).

## Public tool IDs

```text
python_execute
cgal_surface_remesh
matlab_execute
sage_execute
regina_inspect
regina_propose_or_apply
```

These six IDs represent five tool types. Regina deliberately exposes inspection
and mutation separately.

Code that needs discovery or deployment metadata should consume
`MATH_TOOL_SPECS` / `MATH_TOOL_DESCRIPTORS`; it should not duplicate public IDs,
environment-variable names, or bridge limits. Tool-specific executor creation
remains inside the shared MCP bridge.

## Exact names and YAML presets

`tools` is an allowlist: omitted tools are disabled and their schemas are not
sent to the Agent. Select exact IDs when a task needs a narrow surface:

```yaml
tools:
  - python_execute
  - regina_inspect
  - regina_propose_or_apply
```

Or use one named preset, optionally followed by exact IDs:

```yaml
tools:
  - preset-math-topology
  - python_execute
```

| Preset | Expanded IDs |
| --- | --- |
| `preset-math-all` | All six Math IDs; use only when every schema and dependency is needed |
| `preset-math-compute` | `python_execute`, `matlab_execute`, `sage_execute` |
| `preset-math-geometry` | `cgal_surface_remesh` |
| `preset-math-topology` | `regina_inspect`, `regina_propose_or_apply` |

Presets work in role-level and runtime-level `tools`. Expansion is stable,
overlap is de-duplicated, and an unknown `preset-math-*` name fails before an
Agent process starts. The expanded explicit IDs are what configuration labels,
schema validation, MCP startup, and trajectories consume.

One Agent invocation uses one stdio MCP server; individual tools do not reserve
network ports. Only selected ToolSpecs appear in `tools/list`, and MATLAB,
CGAL, SageMath, Regina, and the Python sandbox do not start merely because a
schema is listed. Their heavyweight resource is acquired on first invocation.

## External-Agent configuration

Grant any compatible subset under `runtime.options.tools`:

```yaml
runtimes:
  solver:
    type: external
    options:
      agent: codex
      model: gpt-5.6-sol
      concurrency: 1
      tools:
        - python_execute
        - sage_execute
        - regina_inspect
        - regina_propose_or_apply
      tool_result_feedback: guided
      session:
        model: gpt-5.6-sol
        sandbox: workspace-write
        timeout_s: 900

environment:
  type: none
```

The composition root creates one AlphaApollo MCP server, advertises only the
granted tools, and configures the harness-specific client. For native Codex it
also auto-approves only these IDs. Claude Code and pi retain their existing
strict/no-built-in requirements.

Use `environment.type: none` for a mixed direct-MCP grant containing CGAL,
MATLAB, SageMath, or generic Regina tools. In `tool_loop` mode, when an external
Agent is backed by an Environment, all calls must be executable by that
Environment; unsupported host-engine grants now fail configuration before a paid Agent invocation. The
existing explicit Regina Environment remains a separate supported path.

Codex, Claude Code, and Pi Math evolution also support these grants with
`environment_mode: final_response_with_tools`: a separate parent-owned tool
bridge executes calls while the Circle Packing Environment scores final
candidates. See the [Circle Packing recipe](../circle_packing/EXTERNAL_AGENTS.md).

When `cgal_surface_remesh` is included, its existing four-call safety budget is
the global budget for that routed bridge, including mixed grants. Split CGAL
into a separate Agent session if another experiment needs more non-CGAL calls.

For a native AlphaApollo runtime, `python_execute` can be granted with the
ordinary built-in tools under `environment.type: default`. Host professional
engines require the external-Agent MCP path above (or Regina's existing explicit
legacy Environment); invalid native configurations fail before a model call.

Do not add a second `session.mcp_servers.alphaapollo` declaration. A runtime
grant and a manually declared server would create two authorities and is
rejected.

### Raw versus guided result feedback

External runtimes may set `options.tool_result_feedback` to one of two modes:

| Mode | Agent observation |
| --- | --- |
| `raw` | Canonical result fields only: stdout/stderr, exit code, artifacts, and the typed error |
| `guided` | The same canonical result plus bounded deterministic `guidance` on failures (default) |

This switch changes presentation after execution. It does not rerun the tool,
change scoring, hide raw fields, or turn guidance into Verifier feedback. An
explicit feedback mode requires at least one AlphaApollo tool; omit the option
when `tools: []` is the no-Apollo-tool arm.

For a controlled feedback comparison, freeze the descriptions, tool selection,
model, tasks, harness, repeats, and budgets, and vary only this key. For a tool
availability comparison, freeze the feedback mode and vary only `tools`. Record
any native tools that the harness still exposes; `tools: []` means no
AlphaApollo tools, not necessarily no tools of any kind.

## Discovery

At session start the harness receives each selected canonical `ToolSpec` through
MCP `tools/list`. Discovery is lazy: listing MATLAB does not start an Engine and
listing Regina does not import its optional binding.

Example expected names for a mixed grant:

```text
read
python_execute
cgal_surface_remesh
matlab_execute
sage_execute
regina_inspect
regina_propose_or_apply
```

## Representative calls

### Python

```json
{
  "name": "python_execute",
  "arguments": {
    "code": "from math import factorial\nfactorial(10)",
    "timeout": 30
  }
}
```

Python runs in the networkless shared execution sandbox. Use it for general
calculation or bounded search, not as an authoritative Verifier.

This sandbox is not the external Agent workspace. Files produced by host-engine
tools are not implicitly mounted into Python; pass bounded textual results or
use an explicit artifact/materialization step instead.

### CGAL

```json
{
  "name": "cgal_surface_remesh",
  "arguments": {
    "input_mesh": "candidate.off",
    "output_mesh": "candidate-remeshed.off",
    "face_budget": 50000,
    "focus": "quality",
    "batch_faces": 1000,
    "target_edge_scale": 0.8,
    "placement_policy": "lindstrom_turk",
    "timeout": 300
  }
}
```

Build the pinned image first. Input and output paths must stay in the Agent
workspace and be distinct. The adapter returns preview metrics plus an adjacent
digest-bound receipt; only the task Verifier may accept or score the candidate.
The original interface, real-run evidence, and compatibility rationale are
recorded in [Issue #322](https://github.com/tmlr-group/AlphaApollo/issues/322)
and [PR #323](https://github.com/tmlr-group/AlphaApollo/pull/323).

### MATLAB

```json
{
  "name": "matlab_execute",
  "arguments": {
    "code": "A = [1 2; 3 4]; disp(det(A));",
    "timeout": 60
  }
}
```

The bridge environment needs the matching MATLAB Engine package and license.
MATLAB Runtime alone is insufficient.

### SageMath

```json
{
  "name": "sage_execute",
  "arguments": {
    "code": "R.<x> = PolynomialRing(QQ); print((x^4 - 1).factor())",
    "timeout": 60
  }
}
```

Put `sage` on PATH or set `ALPHAAPOLLO_SAGE_COMMAND` before the Workflow starts.

### Regina

First call `regina_inspect` with a complete state, then use the exact returned
state-local locator with `regina_propose_or_apply`. Do not invent crossing or
arc indices and do not treat a tool move as accepted until the task Verifier
replays it.

## Result handling

Every MCP result uses the canonical observation payload. Success:

```json
{
  "ok": true,
  "call_id": "mcp-123",
  "tool_id": "python_execute",
  "stdout": "3628800\n",
  "stderr": "",
  "exit_code": 0,
  "artifacts": []
}
```

Attempted failure:

```json
{
  "ok": false,
  "status": "failed",
  "call_id": "mcp-456",
  "tool_id": "sage_execute",
  "stdout": "",
  "stderr": "SageMath executable not found: sage",
  "exit_code": 127,
  "artifacts": [],
  "error": {
    "stage": "execute",
    "code": "nonzero_exit",
    "attempted": true
  }
}
```

A rejected schema, allowlist, policy, or sandbox-acquisition request has
`attempted=false` and no `ToolCallRecord`. Harness code must preserve this
distinction in trajectories and must not convert missing dependencies into
mathematically invalid candidates.

For new runs, direct external-Agent calls are also projected into the durable
evaluation ledger as one `ToolCalled` or `ToolFailed` event per normalized call.
Reports therefore count namespaced AlphaApollo MCP calls, public
`python_execute` failures/repairs, and external-provider token aliases. Earlier
trajectory ledgers that omitted these events cannot be repaired retroactively;
rerun an experiment before comparing its tool-cost fields with this contract.

In the default `guided` mode, failed MCP results for the Math tools also include
a deterministic `guidance` field. Budget, timeout, and cancellation codes first
select a shared retry rule; other failures use tool-specific guidance explaining
arguments or runtime setup—for example, use a complete Regina state/digest, set
`ALPHAAPOLLO_SAGE_COMMAND`, install the matching MATLAB Engine, build the CGAL
image, or verify rootless Podman. This field is added only on failure and does
not hide the original stage, code, stderr, exit code, or attempted flag. In
`raw` mode the same failure omits only `guidance`.

## Tool-specific setup

```bash
# Shared MCP bridge and tests
python -m pip install -e ".[mcp,test]"

# Python
podman pull docker.io/library/python:3.11-slim

# CGAL
podman build --tag alphaapollo-cgal-remesh:6.1.1 \
  examples/math/cgal_remeshing/tool

# Regina
python -m pip install -e ".[math-regina]"
```

Install SageMath through its supported distribution and MATLAB Engine using the
instructions matching the licensed MATLAB release; they are intentionally not
installed by the base package.

## Validation commands

Offline contract and composition tests:

```bash
pytest -q \
  tests/unit/common/execution/tools/math \
  tests/unit/common/execution/tools/test_cgal.py \
  tests/unit/common/execution/tools/test_matlab.py \
  tests/unit/common/execution/tools/test_sage.py \
  tests/unit/common/environment/test_routed_tool_bridge.py \
  tests/unit/reasoning/runtime/test_external_bridge.py \
  tests/integration/workflows/test_external_runtime.py
```

Opt-in real Python/MCP/Podman smoke:

```bash
ALPHAAPOLLO_LIVE_MATH_TOOLS=1 \
  pytest -q tests/unit/reasoning/runtime/test_external_bridge.py \
  -k live_entrypoint_executes_public_python
```

Checks requiring an installed CGAL image, licensed MATLAB, SageMath, or Regina
must state the missing runtime and remain skipped or report the canonical
unavailable result. Do not replace them with fake success claims.

The exact A100 results, skipped environments, and representative Python+Regina
Agent call sequence are retained in the PR #499 discussion. Generated run
directories and long experiment records are intentionally not source files.

## Repeated calls and Workflow rounds

An Agent may call different selected tools repeatedly within one MCP session;
the server serializes calls so shared resources cannot race. Across Workflow
rounds, `reuse_workspace: true` may preserve task files, but each new external
Agent invocation starts a fresh MCP process. Do not assume Python/Sage
interpreter variables or a MATLAB Engine survive across separate Agent
invocations; persist only task-approved files or explicit serialized states.

## Harness/evolving acceptance

For each advertised harness and evolving combination, retain evidence that:

1. `tools/list` exposed only the configured IDs and schemas;
2. the Agent issued the recorded call rather than a wrapper fabricating it;
3. the canonical result returned to the next reasoning/revision turn;
4. candidate materialization and authoritative scoring remained Workflow /
   Environment / Verifier owned;
5. timeout, unavailable dependency, nonzero execution, and cleanup behavior
   remained distinct;
6. all child processes and containers were gone after completion or timeout.

Do not claim tool benefit without a matched control. A successful invocation is
integration evidence, not proof that the tool improved mathematical quality.
