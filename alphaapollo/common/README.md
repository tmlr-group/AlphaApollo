# AlphaApollo Common

`alphaapollo.common` retains shared Apollo adapters and supported compatibility
imports. Reusable generation, artifact/memory storage, workspace/tool dispatch,
robot contracts and lifecycle mechanisms are owned by Core. Apollo retains
model projection, grants, grading hooks, task event binding and domain adapters.
The module map below describes supported imports and behavior; forwarded Core
mechanisms are not second implementations. See the
[current ownership map](../../docs/refactor/652/architecture.md).

## Ownership

- `artifacts/`: exact aliases for Core artifact references and array descriptors.
- `generation/`: model-generation transports: the text contract/backends
  from Issue #185 and the provider-neutral VLA subpackage from #294, including optional inference servers.
- `environment/`: task action projection and Environment transitions.
- `execution/`: typed tools, isolated backends, sessions, and workspaces.
- `grader/`: policy-free answer grading plus protected domain ranking graders.
- `prompts/`: canonical prompt resources and policy-free rendering shared by
  Learning and Reasoning.
- `trajectory/`: compatibility aliases for `alphaapollo.records.trajectory`.

## Module map

Some established modules intentionally expose more than one closely related
primitive. Their filenames are kept stable for import compatibility:

- `execution/tools/robotics/perception.py` owns declared perception binding
  capabilities, their ToolSpec projection, and request enforcement. The
  [perception capability contract](../../docs/design/robotics-perception-capabilities.md)
  describes route defaults and the distinction between operator declarations
  and verified service identity.

- `generation/base.py` and `generation/backends/` forward to Core text generation.
  `generation/vla/` is a parallel VLA inference package: `base.py` owns
  `VLAPolicy` for encoded inputs/raw outputs and `PublicVLAAdapter` for public
  observations/validated action chunks. Direct and Agent evaluation consume the
  latter; the OpenPI factory returns it. `OpenPIAdapterProtocol` remains an
  identity alias for existing imports. `result.py` owns the provider-neutral
  validated action result, and `adapters/` owns benchmark-specific model-boundary
  conversion. The former execution-tool result paths remain compatibility
  re-exports. This package owns no robot execution, Agent, or Workflow policy.
  Its public names load on demand so serving entry points do not import
  numerical adapters.
- `generation/vla/serving/openpi/` owns the installed LIBERO OpenPI
  launcher, source/runtime preflight, and Python server. The client stays in
  `generation/vla/openpi.py`; model-boundary conversion stays in `adapters/`.
  Serving has no Workflow dependency. Workflow consumes its packaged resources
  and owns managed process startup, readiness, and shutdown. See the
  [service deployment/support matrix](generation/vla/serving/openpi/README.md).
  The [VLA transform and lifecycle table](../../docs/design/robotics-vla-adapter-lifecycle.md)
  records the currently supported LIBERO and RoboCasa model boundaries and
  resource ownership.
- `environment/default/environment.py` is the stable default Environment facade.
  Tool bridges, the single-episode lifecycle, and outcome projection live in
  focused sibling modules under `environment/default/`.
- `environment/robotics/environment.py` owns `RobotEnvironment`, its episode
  lifecycle, tool routing, budget precedence and termination decisions. The
  class stays at its established import path. `robotics/projection.py` owns
  planner-visible observations and message assembly; `robotics/_recording.py`
  owns audit event payloads, raw tool captures and event-sink failure isolation.
  Recording receives the environment's session explicitly and never advances
  or terminates it. Prose and tool observation paths remain separate because
  their budget and advisory-claim semantics differ.
- `environment/model_content.py` owns the transport-neutral block and encoded
  image ceilings shared by Environment projections and external bridges, so a
  projection cannot return content that the next boundary is guaranteed to
  reject.
- `environment/circle_packing/` owns the OpenEvolve-compatible task prompt,
  response projection, isolated candidate execution, and trusted packing
  evaluation. Benchmark code does not enter the generic execution or Learning
  layers.
- `execution/sandbox/docker.py` owns the Docker CLI environment and backend.
  `sandbox/local.py` owns host-local subprocess execution,
  `sandbox/manager.py` selects a backend, and
  `execution/sandbox/podman.py` owns the stable rootless Podman facade.
  Podman subprocess runners, CLI lifecycle,
  and backend adaptation live under `sandbox/_podman/`. The former imports
  from `docker.py` and all established `execution/backends/` paths remain
  available as compatibility aliases.
- `execution/session.py` is the stable session import facade. Backend borrowing,
  runtime sessions, the Environment-facing tool gateway, and the legacy session
  live in focused `execution/_session/` modules. `execution/tools/gateway.py`
  owns pre-execution authorization.
- `execution/workspace.py` is the stable workspace import facade. Its internal
  implementations are separated under `execution/_workspace/` into artifact
  storage, leases, snapshots, host exports, and disposable verifier staging.
- `execution/output.py` owns backend-neutral bounded output capture and rendering.
  Podman runners and shell tools depend on this lower-level primitive instead
  of sandbox backends importing tool builtins.
- `execution/tools/base.py` owns the runtime `ToolResponse` contract. Producers
  may explicitly declare `stdout_format="json"`; construction validates finite
  JSON, and projection preserves it within the caller's output budget. An
  oversized JSON result becomes an explicit projection error while the original
  response and audit stay intact. Ordinary text streams keep their existing
  tail-oriented limits. This opt-in is independent of tool names and does not
  change persistent audit schemas or bypass operator limits.
- `execution/tools/web/` owns search-provider adapters, public HTTP destination
  validation, deadline-bounded page/PDF reading and evidence artifacts. Native
  Workflow and external MCP composition reuse its canonical specs, executor
  and selected-provider environment validation.
  Source artifact flags also follow direct tool-response and observation
  captures, so clean trajectory export and replay exclude both copies.
- `execution/robotics/` owns only policy-free robot contracts and Backend
  capabilities. `schemas.py` owns action layouts, capabilities, requirements,
  and match results; `protocol.py` owns the optional capability interface,
  capability reading, and semantic matching. `episode.py` adapts a private
  `RobotBackend` to the public `RobotEpisode` interface without adding that optional extension to its five
  required methods. `orientation.py` owns stored-to-planner-visible raster and
  pixel transforms; `protocol.py`, `schemas.py`, `geometry.py`, and `backends/`
  define the remaining shared primitives. Evaluation controllers,
  interactions, evaluation methods, Profiles, manifests, and metrics live under
  `alphaapollo.reasoning.robotics` and are not re-exported from Common.
  The JSON-bearing `RobotTask`, `RobotObservation`, `RobotAction`,
  `RobotResetResult`, and `RobotTransition` records support `record.copy(**changes)`
  for validated updates: existing frozen JSON is thawed and frozen again, and
  supplied changes replace whole fields using the normal constructor contract.
  For example, `task.copy(instruction="pick up the cup")` preserves nested task
  metadata. Pass plain JSON for changed JSON fields; use `record.to_dict()` when
  editing an existing payload. Direct `dataclasses.replace` is not the supported
  copy operation for these records. Reset and transition copies retain their typed
  observation unless explicitly replaced; use `observation.copy()` when an
  independent observation (including its artifact references) is needed.
- `execution/sandbox/local.py` bounds wall clock, CPU time and open files, and
  bounds address space where the platform enforces `RLIMIT_AS` (macOS does not,
  and says so). It does **not** bound process count at any setting: `RLIMIT_NPROC`
  is enforced per real uid rather than per sandbox, so the OS's per-user limit is
  the only backstop and `max_processes` is refused rather than applied as
  something else. A per-sandbox process cap means the Podman backend, whose
  `--pids-limit` is a per-container cgroup limit.
- `execution/process_group.py` owns group-wide signalling of sandboxed children,
  so a timeout stops the whole subtree instead of orphaning what the command
  spawned. Every backend that spawns one starts it with `start_new_session=True`
  and stops it through this primitive; the two halves are one contract.
- `execution/tools/builtins/shell.py` is the stable shell-tool facade. Bash
  adaptation and compatibility Python execution live under
  `execution/tools/builtins/_shell/`.
- `execution/tools/builtins/files.py` is the stable workspace-tool facade.
  Worker source, command construction, and host-side adapters live separately
  under `execution/tools/builtins/_files/`.
- `execution/tools/cgal.py` owns the optional, model-callable CGAL remeshing
  boundary: workspace-confined mesh paths, bounded controls and output, an
  isolated networkless Podman process, and a digest-bound candidate receipt.
  Task-specific scoring and acceptance remain outside Common.
- `grader/bio/` owns public Bio row identity, exact-index submissions,
  PerturbHD metrics, Podman isolation, budgets, and the test-once bundle.
  Protected labels do not cross this grading boundary. Bio grading code imports
  this package directly; the former `execution/bio/evaluation/` compatibility
  package has been removed.
- `execution/tools/mcp.py` owns MCP server projection for every tool bridge;
  `execution/tools/mcp_content.py` validates shared inline text/image blocks.
  The external runtime content module re-exports these converters for compatibility.
- `execution/tools/robotics/__init__.py` keeps the public tool imports. Its
  `catalog.py` owns the executable, finish, and observation declarations;
  `primitives.py` and `control_arm.py` declare their own action requirements;
  `executor.py` binds and combines those requirements, calls the shared Robotics
  protocol matcher, and dispatches granted tool families through one cleanup
  owner. The [action capability contract](../../docs/design/robotics-action-capabilities.md)
  records the support and refusal matrix. `build_robotics_tool_executors`
  accepts explicit `tool_ids`, optional
  providers, VLA action limits, and already-bound executor overrides. It checks
  grants and required providers before construction, builds only granted
  executable families, and leaves finish/observation handlers to RobotEnvironment.
  Omitting `tool_ids` retains the full executable catalog and requires both
  providers. `RoboticsToolExecutor.close()` closes shared handlers once; it
  preserves each handler's ownership of or borrowing from its provider/Episode.
- `execution/tools/robotics/serving/sam3.py` owns the optional SAM3 MCP
  perception server and the installed `alphaapollo-sam3` command. It reads
  public image artifacts and writes numbered overlays in the shared ArtifactStore.
  `robotics/perception.py` keeps tool contracts and depth grounding;
  `robotics/mcp.py` keeps client adaptation. The operator owns the server process;
  Workflow connects to its configured endpoint. The source example delegates to
  this package. See the [service guide](execution/tools/robotics/serving/README.md).
- `execution/tools/bio/scientific.py` owns the STATE-facing ToolSpecs and typed
  executor. `environment/bio/environment.py` binds that executor to the shared
  `DefaultEnvironment` grant and budget policy.
- `execution/tools/matlab.py` and `execution/tools/sage.py` own the optional,
  generic model-callable engine tools. Domain operations, scoring, and rendering
  remain with their examples; the existing Workflow owns round control and
  retention.
- `execution/tools/math/regina.py` owns the bounded, model-visible Regina
  ToolSpecs, reconstructable knot state, and one-shot subprocess lifecycle.
  `_regina_worker.py` is the only Common module that imports the optional Regina
  binding; task verification and knot-demo policy remain under `examples/math`.
- `execution/tools/math/catalog.py` is the unified, model-visible Math discovery
  surface for Python, CGAL, MATLAB, SageMath, and Regina. Its immutable
  descriptors also own execution-kind, environment-forwarding, bridge-limit,
  and failure-guidance metadata; YAML preset names expand here to explicit IDs.
  Workflow and MCP composition therefore do not duplicate tool-specific
  switches. It imports contracts, not vendor runtimes, and starts no engine
  during `tools/list`.
- `execution/tools/math/python.py` adds the structured `python_execute` tool on
  the existing networkless execution sandbox. The internal `python` ID and
  `<python_code>` protocol remain unchanged for compatibility.
- `trajectory/recorder.py` is the stable recording facade. Episode assembly,
  capture contracts, sinks, bounded sanitization, and typed replay live in
  focused `trajectory/_recorder/` modules.

Within these modules, section comments make contract and lifecycle boundaries
explicit, while private helpers stay close to the code they support. Canonical
ownership follows the package named above (`common.execution`,
`common.trajectory`, and so on); cross-package re-exports are convenience or
compatibility surfaces rather than ownership declarations.

Persistent records live in the owning component's `schemas.py`; Common has no
global schema package.

## Forbidden

- consumer-specific prompt selection, revise/stop policy, or verifier policy;
- Learning runtime `DataProto`, reward, advantage, or trainer policy;
- Evolving memory, skill-selection, or agent policy;
- scheduler, branch, global-budget, or product workflow policy;
- a universal registry for unrelated extension points.

`common` must not import implementations from `reasoning`, `learning`, or
`evolving`. Product-facing composition belongs in `workflows`.

See the canonical [architecture design](../../docs/design/refactor/ARCHITECTURE.md)
and [group merge guide](../../docs/design/refactor/MERGE-GUIDE.md).

## Benchmark backend layout

A benchmark package keeps its public Backend export in `__init__.py`. Use these
single-word module names when the corresponding responsibility needs a file:

| Module | Responsibility |
| --- | --- |
| `adapter.py` | Implement RobotBackend: task validation, reset, actions and lifecycle. |
| `protocol.py` | Align the upstream harness with the benchmark's official evaluation rules. |
| `observation.py` | Convert images and robot state; retain depth and camera geometry. |
| `runtime.py` | Verify simulator versions and imported source locations. |
| `tasks.py` | Resolve task registries and initial states, when this outgrows `adapter.py`. |

LIBERO, RoboCasa and RoboDojo implement these responsibilities under their
respective `execution/robotics/backends/<benchmark>/` packages. Their public
Backend imports remain stable. `control.py` contains motion conversion where
it is substantial; do not create empty modules to match a layout.

Shared `backends/harness.py` verifies the pinned harness and owns the MuJoCo
simulator thread. RoboDojo uses the same verified harness loader, with
`robodojo/worker.py` and `session.py` owning one isolated Isaac worker per case.
Its `rpc.py` retains the pinned native codec, while `protocol.py` enforces the
frozen-layout reset and exact native termination semantics. `contracts.py`
owns its task/action catalog; `robodojo_protocol.py` only preserves old imports.
`robotics/services.py` owns bounded process-group cleanup; policy serving lives
in `generation/vla/serving/robodojo.py`, independently of evaluation methods.

`robotics/sources.py` delegates to the canonical Core manifest and source locator,
preserving the Apollo checkout fallback. Benchmark-specific validation belongs in
`runtime.py`. The stdlib-only `robotics/containers.py` bootstrap retains a checked
metadata snapshot while it owns the supported MuJoCo image commands;
RoboDojo uses the operator's existing Isaac and policy environments.
See [harness installation](../../docs/environments/robotics-harness.md) and
[RoboDojo setup and scope](../../examples/robotics/ROBODOJO.md).

Robotics `execution/robotics/evidence.py` records context-local execution boundaries
for the existing Episode and Environment snapshots; see the
[execution readback contract](../../docs/design/robotics-execution-readback.md).
