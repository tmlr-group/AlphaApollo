# Using Apollo Math tools from Agent harnesses

This guide shows how to grant the Apollo Math tools (Python, CGAL, MATLAB,
SageMath, Regina) to Agent harnesses and evolutionary-search workflows. Use the
shared Workflow configuration and the public tool IDs below; do not construct
CGAL, MATLAB, SageMath, Regina, or Python executors inside a harness.

Architecture and capability boundaries are documented in
[`docs/guides/reasoning/math-tools.md`](../../docs/guides/reasoning/math-tools.md).

## Public tool IDs

| Tool ID | Tool type | Runs in |
| --- | --- | --- |
| `python_execute` | Python | Networkless shared execution sandbox |
| `cgal_surface_remesh` | CGAL | Pinned CGAL container image |
| `matlab_execute` | MATLAB | Persistent MATLAB Engine for Python (licensed MATLAB) |
| `sage_execute` | SageMath | Host `sage` subprocess |
| `regina_inspect` | Regina | Host subprocess with the Regina binding (`math-regina` extra) |
| `regina_propose_or_apply` | Regina | Host subprocess with the Regina binding (`math-regina` extra) |

These six IDs cover five tool types; Regina deliberately exposes inspection and
mutation separately.

Code that needs discovery or deployment metadata should consume
`MATH_TOOL_SPECS` / `MATH_TOOL_DESCRIPTORS` rather than duplicating public IDs,
environment-variable names, or bridge limits. Tool-specific executor creation
stays inside the shared MCP bridge.

## Setup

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

- **SageMath:** install through its supported distribution, then put `sage` on
  `PATH` or set `ALPHAAPOLLO_SAGE_COMMAND` before the Workflow starts.
- **MATLAB:** install the MATLAB Engine package matching the licensed MATLAB
  release in the bridge environment. MATLAB Runtime alone is insufficient.

Neither SageMath nor MATLAB is installed by the base package.

## Selecting tools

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

- Presets work in role-level and runtime-level `tools`.
- Expansion is stable and overlap is de-duplicated.
- An unknown `preset-math-*` name fails before an Agent process starts.
- Configuration labels, schema validation, MCP startup, and trajectories all
  consume the expanded explicit IDs.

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
also auto-approves only these IDs. Claude Code and Pi keep their strict
(no built-in tools) requirements.

Rules and limits:

- **Mixed host-engine grants.** Use `environment.type: none` for a direct-MCP
  grant containing CGAL, MATLAB, SageMath, or generic Regina tools.
- **Environment-backed `tool_loop` mode.** When an external Agent is backed by
  an Environment, every granted tool must be executable by that Environment;
  unsupported host-engine grants fail configuration before a paid Agent
  invocation. The Regina Environment (`environment.options.tool_executor:
  regina`) is a separate supported path that accepts only the two Regina tools.
- **Math evolution with tools.** Codex, Claude Code, and Pi Math evolution also
  accept these grants with `environment_mode: final_response_with_tools`: a
  separate parent-owned tool bridge executes calls while the Circle Packing
  Environment scores final candidates. See the
  [Circle Packing recipe](circle_packing/EXTERNAL_AGENTS.md#apollo-tools-during-evolution).
- **CGAL timeout.** A grant containing `cgal_surface_remesh` uses a 600-second
  timeout per tool call.
- **One bridge authority.** Do not add a second
  `session.mcp_servers.alphaapollo` declaration. A runtime grant plus a manually
  declared server would create two authorities and is rejected.

### Native AlphaApollo runtimes

A native runtime can grant `python_execute` alongside the ordinary built-in
tools under `environment.type: default`. Host professional engines require the
external-Agent MCP path above or the Regina Environment; invalid native
configurations fail before a model call.

### Raw versus guided result feedback

External runtimes may set `options.tool_result_feedback`:

| Mode | Agent observation |
| --- | --- |
| `raw` | Canonical result fields only: stdout/stderr, exit code, artifacts, and the typed error |
| `guided` | The same canonical result plus bounded deterministic `guidance` on failures (default) |

- The switch changes presentation after execution only. It does not rerun the
  tool, change scoring, hide raw fields, or turn guidance into Verifier
  feedback.
- An explicit feedback mode requires at least one AlphaApollo tool; omit the
  option when `tools: []` is the no-Apollo-tool arm.

For a controlled feedback comparison, freeze the descriptions, tool selection,
model, tasks, harness, repeats, and budgets, and vary only this key. For a tool
availability comparison, freeze the feedback mode and vary only `tools`. Record
any native tools the harness still exposes: `tools: []` means no AlphaApollo
tools, not necessarily no tools of any kind.

## Discovery and lifecycle

- **One server per invocation.** One Agent invocation uses one stdio MCP
  server; individual tools do not reserve network ports.
- **Lazy discovery.** At session start the harness receives each selected
  canonical `ToolSpec` through MCP `tools/list`. Only selected ToolSpecs are
  listed, and listing does not start anything: MATLAB, CGAL, SageMath, Regina,
  and the Python sandbox acquire their heavyweight resource on first
  invocation (listing MATLAB does not start an Engine; listing Regina does not
  import its optional binding).
- **Repeated calls.** An Agent may call different selected tools repeatedly
  within one MCP session; the server serializes calls so shared resources
  cannot race.
- **Across Workflow rounds.** `reuse_workspace: true` may preserve task files,
  but each new external Agent invocation starts a fresh MCP process. Do not
  assume Python/Sage interpreter variables or a MATLAB Engine survive across
  separate Agent invocations; persist only task-approved files or explicit
  serialized states.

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
calculation or bounded search, not as an authoritative Verifier. This sandbox
is not the external Agent workspace: files produced by host-engine tools are not
mounted into Python. Pass bounded textual results or use an explicit
artifact/materialization step instead.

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

Build the pinned image first (see [Setup](#setup)). Input and output paths must
stay in the Agent workspace and be distinct. The adapter returns preview
metrics plus an adjacent digest-bound receipt; only the task Verifier may
accept or score the candidate.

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

### Regina

1. Call `regina_inspect` with a complete state.
2. Pass the exact returned state-local locator to `regina_propose_or_apply`.

Do not invent crossing or arc indices, and do not treat a tool move as accepted
until the task Verifier replays it.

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

- **Not attempted.** A rejected schema, allowlist, policy, or
  sandbox-acquisition request has `attempted=false` and no `ToolCallRecord`.
  Harness code must preserve this distinction in trajectories and must not
  convert missing dependencies into mathematically invalid candidates.
- **Guidance.** In the default `guided` mode, failed Math tool results also
  include a deterministic `guidance` field:
  - budget, timeout, and cancellation codes select a shared retry rule;
  - other failures get tool-specific advice on arguments or runtime setup (for
    example, use a complete Regina state/digest, set `ALPHAAPOLLO_SAGE_COMMAND`,
    install the matching MATLAB Engine, build the CGAL image, or verify rootless
    Podman).

  Guidance is added only on failure and does not hide the original stage, code,
  stderr, exit code, or attempted flag. In `raw` mode the same failure omits
  only `guidance`.
- **Evaluation ledger.** Direct external-Agent calls are projected into the
  durable evaluation ledger as one `ToolCalled` or `ToolFailed` event per
  normalized call. Reports therefore count namespaced AlphaApollo MCP calls,
  public `python_execute` failures/repairs, and external-provider token aliases.
  Ledgers written before these events existed cannot be repaired retroactively;
  rerun an experiment before comparing its tool-cost fields with this contract.

## Validation

Offline contract and composition tests:

```bash
pytest -q \
  tests/unit/common/execution/tools/math \
  tests/unit/common/execution/tools/test_cgal.py \
  tests/unit/common/execution/tools/test_matlab.py \
  tests/unit/common/execution/tools/test_sage.py \
  tests/unit/common/execution/tools/test_mcp_content.py \
  tests/unit/common/environment/test_routed_tool_bridge.py \
  tests/unit/reasoning/runtime/test_external_mcp_lifecycle.py \
  tests/integration/workflows/test_external_runtime.py \
  tests/integration/workflows/memory/test_math_external_tools.py
```

Checks that need an installed CGAL image, licensed MATLAB, SageMath, or Regina
must state the missing runtime and remain skipped or report the canonical
unavailable result. Do not replace them with fake success claims. Keep
generated run directories and long experiment records outside the source tree.

### Harness and evolution acceptance

For each advertised harness and evolution combination, retain evidence that:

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
