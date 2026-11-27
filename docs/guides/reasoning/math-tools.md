# Unified Apollo Math tools

This document defines the shared registration and Agent-facing contract for
Apollo's five Math tool types: Python, CGAL, MATLAB, SageMath, and Regina. It
describes current implemented behavior. Task policy, candidate acceptance,
incumbent selection, and mathematical scoring remain Verifier responsibilities.

## Public surface

Five tool types currently expose six model-visible tool IDs because Regina
separates inspection from state mutation:

| Type | Tool ID | Role | Execution boundary | Main dependency |
| --- | --- | --- | --- | --- |
| Python | `python_execute` | General computation and bounded search | Networkless shared execution sandbox | Rootless Podman and the configured Python image |
| CGAL | `cgal_surface_remesh` | Bounded surface remeshing | Dedicated networkless CGAL container | Built `alphaapollo-cgal-remesh:6.1.1` image |
| MATLAB | `matlab_execute` | Evaluate MATLAB source in one lazy persistent session | Bridge operating-system account | Licensed MATLAB plus matching Engine for Python |
| SageMath | `sage_execute` | Evaluate SageMath source | Bounded child process under the bridge account | `sage` or `ALPHAAPOLLO_SAGE_COMMAND` |
| Regina | `regina_inspect` | Inspect a complete serialized knot state | Bounded Regina worker subprocess | `math-regina` optional extra |
| Regina | `regina_propose_or_apply` | Enumerate or apply one explicit Reidemeister move | Bounded Regina worker subprocess | `math-regina` optional extra |

`MATH_TOOL_DESCRIPTORS` in `alphaapollo.domains.math.tools` is the one
ordered registration authority. `MATH_TOOL_SPECS` and `MATH_TOOL_IDS` are
derived projections used for discovery. Each immutable descriptor couples a
`ToolSpec` to composition-only metadata: execution kind, the allowlisted
deployment variables to forward, deterministic failure guidance, and any
bridge timeout/call-budget override. `MATH_TOOL_PRESETS` provides small
YAML-facing named selections that expand to the same explicit IDs.
Importing the catalog does not import MATLAB, SageMath, CGAL, or Regina vendor
runtimes and does not start a process.

## Shared contracts

Math tools consume Core execution contracts and Apollo grants/message bindings:


```text
ToolSpec          registration, description, JSON parameter schema
ToolCatalog       schema validation and lookup
ToolRequest       provider-neutral invocation
ExecutionContext  system-owned session, actor, workspace, and timeout
ToolError         rejected before execution
ToolResponse      canonical attempted-call response
ToolCallRecord    persistent execution/audit record
ToolBridgeResult  canonical Agent observation
```

An Agent-visible call follows one path:

```text
tools/list
    -> MATH_TOOL_SPECS
Agent function call
    -> ToolRequest
    -> RoutedToolBridge shared validation and global budget
    -> tool-specific bridge/executor
    -> ToolResponse + ToolCallRecord
    -> one canonical structured MCP result
    -> Agent trajectory
```

The common result payload retains the same top-level fields for every tool:

```json
{
  "ok": true,
  "call_id": "mcp-123",
  "tool_id": "python_execute",
  "stdout": "42\n",
  "stderr": "",
  "exit_code": 0,
  "artifacts": []
}
```

Pre-execution failures use `status=rejected` with a typed `stage`, `code`, and
message. Attempted execution failures use `status=failed`, retain stdout,
stderr, exit code, and artifacts, and set `attempted=true`. A missing runtime is
not a mathematically invalid answer. For Math tools delivered through MCP, a
failed result also carries deterministic `guidance` describing the valid usage
or dependency correction; successful results never carry this field.

Workflow evidence interprets this envelope only for Runtime-owned tool transitions
or external calls in the known `alphaapollo.` / `mcp__alphaapollo__` namespace.
Native and third-party output stays opaque content: application JSON keys such
as `tool_id`, `ok`, or `error` do not override the provider's execution status.
Unqualified names alone (including Pi `bash`) do not establish provenance;
Runtime-owned Pi calls retain their canonical transition, while direct native
calls use the normalized provider status and preserve the original content.

## Registration and routing

`ToolCatalog` remains the generic schema authority. The Math catalog aggregates
existing specs plus the additive `python_execute` spec, while
`MathToolDescriptor` prevents Workflow composition from maintaining a second
hard-coded list of host variables and safety limits. Descriptors do not contain
task policy or construct heavyweight executors.

`RoutedToolBridge` owns:

- one catalog validation before dispatch;
- one global per-session tool-call budget;
- mapping each granted ID to its child bridge;
- recording each successful child close once while retrying only children whose
  cleanup previously failed.

It does not own tool-specific execution or mathematical semantics. Child
executors are constructed lazily with respect to heavyweight vendor resources:

- constructing `MatlabExecuteTool` does not start MATLAB;
- listing CGAL does not build or start its image;
- listing SageMath does not start Sage;
- listing Regina does not import the Regina binding;
- listing Python does not acquire a Podman sandbox.

The external MCP entry point now accepts built-in and Math tools together. One
Agent session can therefore receive, for example:

```yaml
tools:
  - read
  - python_execute
  - sage_execute
  - regina_inspect
  - regina_propose_or_apply
```

Calls remain serialized by the MCP server because a shared execution session
must not be mutated concurrently.

Selection is an allowlist. YAML may name exact tool IDs or one of
`preset-math-all`, `preset-math-compute`, `preset-math-geometry`, and
`preset-math-topology`. Presets expand before schema validation, prompt
construction, and MCP startup; unknown presets fail before an Agent starts.
Only the expanded selected schemas enter `tools/list`. One Agent invocation
starts one stdio MCP server, not one network port per tool, and heavyweight
vendor resources remain lazy until their first actual call.

External runtimes also own one presentation-only switch:
`tool_result_feedback: guided` (the default) adds deterministic bounded guidance
to failed MCP results, while `raw` returns only the canonical observation. Both
modes execute the same tool and retain identical raw fields. The composition
root rejects an explicit feedback mode when the runtime has no AlphaApollo tool,
so a no-tool experiment cannot silently claim a feedback treatment that did
nothing.

The same MCP server accepts multiple sequential calls. Interpreter/Engine state
follows the tool-specific rules below; a later Workflow round may reuse the
Agent workspace while starting a fresh Agent/MCP invocation.

A grant containing CGAL uses a 600-second timeout per tool call. Use the
workflow or bridge configuration to set tool call budgets.

## Tool-specific differences that remain load-bearing

### Python

`python_execute` is the public structured tool. It reuses the existing v2
pre-import and implicit-final-print behavior inside the standard isolated
ExecutionRuntime. `timeout` may shorten but never extend the system limit.

The internal `python` ID and `<python_code>...</python_code>` ingress remain
unchanged for compatibility. They remain `model_visible=false`; new external
Agent configurations should use `python_execute`.

### CGAL

The request names workspace-confined input and output meshes plus bounded
remeshing controls. The executor owns the CGAL container and returns a
digest-bound candidate receipt and preview metrics. The task Verifier must
independently score the output mesh.

The CGAL tool uses the same shared surface as the other tools: its canonical
spec/executor is `alphaapollo/domains/math/tools/cgal.py` and its Workflow
example is `examples/math/cgal_remeshing/`. Consumers should use the public ID
and descriptor rather than importing the example's Verifier or rebuilding the
CGAL MCP wiring.

The canonical `ToolSpec` exposes its load-bearing `focus`, `batch_faces`,
`target_edge_scale`, output-replacement, workspace, and Verifier-ownership
meanings directly to the Agent.

### MATLAB

The executor owns one lazy, serialized MATLAB Engine session. Startup,
licensing, evaluation, and timeout failures stay distinguishable. Proxy
variables are removed inside the MCP server process before the local MATLAB
Engine is constructed; other granted tools do not require network access.

### SageMath

The executor launches the configured Sage command in the Agent workspace and
returns bounded stdout/stderr. It does not treat Sage output as an authoritative
task score.

### Regina

Regina retains a complete reconstructable knot state and digest. Inspection and
move application are separate tools. The executor only enumerates/applies
bounded operations; a trusted Verifier replays certificates and decides
retention. The existing native `tool_executor: regina` Environment path remains
supported; the external MCP path can now advertise Regina beside other Math
tools.

## Configuration boundaries

- External Agents use `runtime.options.tools`; the composition root creates one
  MCP declaration and grants only those IDs. Mixed host-engine tools use
  `environment.type: none` for direct MCP, or Codex, Claude Code, or Pi with MathMemory and
  `final_response_with_tools` for a Runtime-owned tool endpoint separate from
  Circle Packing candidate evaluation.
- External Agents may use `runtime.options.tool_result_feedback: raw|guided`.
  It controls only supplementary MCP failure guidance and has no effect on
  execution, result fields, Environment feedback, or Verifier feedback.
- A `tool_loop` Environment-backed external Agent routes every call through that
  Environment. The default Environment supports sandbox tools such as
  `python_execute`, but cannot safely bind CGAL, MATLAB, SageMath, or generic
  Regina host execution to the Agent workspace; those invalid grants are
  rejected before the Agent starts. The explicit legacy Regina Environment is
  the sole retained host-tool exception.
- Native AlphaApollo runtimes may grant `python_execute` beside built-in tools;
  both use the same networkless ExecutionRuntime. Native configuration of host
  Math engines fails before model execution because it has no safely bound
  Agent workspace for those executors.
- Native Codex keeps its own built-in execution tools, so it is not a matched
  tool-only condition. `codex_via_pi` or another harness with removable native
  tools is required for a matched surface.
- The legacy native Regina Environment configuration remains intentionally
  separate. Multi-professional-tool composition is provided through the
  external MCP bridge; it does not silently move host engines into the generic
  Podman sandbox.
- No public IDs were renamed. Existing CGAL, MATLAB, SageMath, Regina, and
  `<python_code>` configurations retain their behavior.

## Dependency and failure behavior

Availability is checked only when a selected tool is invoked, not during
`tools/list`. This permits one portable configuration to expose several tools
while preserving explicit runtime failures:

| Tool | Representative unavailable result |
| --- | --- |
| Python | `sandbox_unavailable` before execution if rootless Podman cannot be acquired |
| CGAL | missing input/image/build dependency as an attempted nonzero result |
| MATLAB | matching Engine package or license/startup failure |
| SageMath | exit 127 with `SageMath executable not found` |
| Regina | structured `installation` error requesting the `math-regina` extra |

Production deployments should run host-engine bridges under a dedicated
operating-system account with only task-workspace access. Tool output is bounded
before it is retained in an Agent prompt.

The shared Python/file sandbox is intentionally separate from the external
Agent workspace used by host engines. A path produced by CGAL, MATLAB, or
SageMath is therefore not automatically visible to `python_execute`. Cross-tool
file transfer requires an explicit artifact/materialization contract; this
change does not add a host mount to the Python sandbox.

## Non-goals

- replace any task Verifier, score, retention rule, prompt, or evolving method;
- install or vendor proprietary/optional scientific runtimes;
- force unlike engines into one sandbox or one executor API;
- make external-Agent text trainable or introduce a new trajectory schema;
- claim that tool availability or a successful call improves model quality;
- run downstream harness or evolving benchmark matrices.

## Validation evidence

In A100 validation, the mixed real MCP entry point listed
Python, CGAL, MATLAB, SageMath, and Regina in one session. The same process then
observed:

- `python_execute`: successful networkless Podman execution, stdout `42`;
- CGAL: explicit missing-workspace-input failure;
- MATLAB: explicit Engine-not-installed failure;
- SageMath: explicit executable-not-found failure;
- Regina: explicit optional-extra installation failure;
- zero retained MCP server process and zero retained container after close.

Unit coverage includes Math catalog order/schema, public Python execution,
RoutedToolBridge selection/budget/close behavior, mixed external-runtime
configuration, real stdio discovery, and existing tool-specific suites.

In a combined live check, one real `gpt-5.6-sol` Codex Agent received Python and
Regina in the same direct MCP session. Across seven successful calls, it used a
Python-computed `10 -> <=9` target, Regina inspection/enumeration/application,
and a second Python check over Regina's returned crossing count. The existing
trusted knot Verifier independently replayed `R3 -> R2_REMOVE`, accepted the
candidate, and retained `10 -> 8` crossings. No Agent/MCP/Regina process or
AlphaApollo container remained after exit. Generated experiment artifacts are
kept outside the source tree.

## Ownership and handoff

`alphaapollo.domains.math.tools` owns semantic tool specifications and adapters.
Core owns reusable execution mechanisms; Apollo tool bindings own grants and
model-facing results. Individual examples own task prompts and Verifiers.
Diana harness and Hebe integrations should consume `runtime.options.tools` and must not import vendor
executors or recreate an MCP server.

See `examples/math/TOOLS.md` for runnable configurations, preset selection,
failure handling, and the handoff contract for harness and optimization validation.

## Math Benchmark Information Flow

`alphadiana.data_preprocess.math.prepare` loads official catalogs into immutable
`MathTask` data records, selects tasks, writes public JSONL, and pins the
mapping and digest in a manifest without importing Workflow configuration or
execution. Official answers and private seeds remain with the evaluator; ALE
public image files are copied into a public-only asset directory.

`alphaapollo.workflows.prepare_math` owns the preparation CLI and Python API,
calling the data layer and binding the generated files to a native `RunConfig`
(workflow graph edits, iteration counts, private-final topology validation,
runtime workspace paths, and `run.yaml` generation). The former data-layer
recipe command reports this migration without forwarding execution; dataset and
manifest formats are unchanged.

Execution uses `alphaapollo.workflows.main`. The packaged Math verifier factory
checks the prepared digest and catalog provenance and preflights selected tasks
before constructing solver steps. Existing Workflow transitions own iteration,
and repeated-run scheduling owns task/repetition cells and workspaces. The
Workflow input reader builds `WorkflowInput` from the public dataset, keeping
lower-level loaders and verifiers dependent only on the Math data contract.

At each public evaluation, the official verifier binds its judgment to a
candidate reference, and the Math adapter retains the best valid finite score.
The explicit terminal `finish` step selects that candidate via the
candidate-selection hook. Optional ALE private scoring runs once after public
selection; keep this step terminal so private evidence never reaches a solver.

Canonical Workflow results retain every step. Native run records copy selected
official evidence into `verification`, and reports group results by task and
benchmark without combining incompatible score units. Error cells retain their
error status rather than fabricating zero scores.

Runtime-owned tool grants and evaluator dependencies remain separate. External
Codex owns its native shell and filesystem tools, which role tool declarations
do not remove. HorizonMath and AlgoTune's host execution acknowledgement
requires external isolation and supplies none itself.

See [evaluation commands](../../../examples/math/README.md#native-evaluation-ale-bench-horizonmath-algotune),
[tool contracts](../../../examples/math/TOOLS.md), and the
[Workflow architecture](../../../alphaapollo/workflows/README.md).
