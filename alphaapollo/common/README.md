# AlphaApollo Common

`alphaapollo.common` contains policy-free infrastructure shared by Reasoning,
Learning, and Evolving.

## Ownership

- `artifacts/`: serializable artifact references and array descriptors.
- `generation/`: model-generation transports: the text contract/backends
  from Issue #185 and the provider-neutral VLA subpackage from #294.
- `environment/`: task action projection and Environment transitions.
- `execution/`: typed tools, isolated backends, sessions, and workspaces.
- `grader/`: policy-free answer grading plus protected domain ranking graders.
- `prompts/`: canonical prompt resources and policy-free rendering shared by
  Learning and Reasoning.
- `trajectory/`: complete episode capture, read-back, and persistence.

## Module map

`execution/robotics/containers.py` owns harness-derived simulator image builds,
validated container launches, and cleanup. It is also a standard-library-only
installation CLI, callable by file path before AlphaApollo is installed. Robotics
Workflow composition remains in `alphaapollo/workflows/_robotics/`.

Some established modules intentionally expose more than one closely related
primitive. Their filenames are kept stable for import compatibility:

- `generation/base.py` and `generation/backends/` own text generation.
  `generation/vla/` is a parallel VLA inference package: its root owns the raw
  mapping-to-mapping contract and optional clients, `result.py` owns the
  provider-neutral validated action result, and `adapters/` owns
  benchmark-specific model-boundary conversion. The former execution-tool
  result paths remain compatibility re-exports. This package owns no robot
  execution, Agent, or Workflow policy.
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
- `execution/robotics/` owns only policy-free robot contracts and Backend
  capabilities. `episode.py` adapts a private `RobotBackend` to the public
  `RobotEpisode` interface; `orientation.py` owns stored-to-planner-visible
  raster and pixel transforms; `protocol.py`, `schemas.py`, `geometry.py`, and
  `backends/` define the remaining shared primitives. Evaluation controllers,
  interactions, evaluation methods, Profiles, manifests, and metrics live under
  `alphaapollo.reasoning.robotics` and are not re-exported from Common.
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
- `grader/bio/` owns public Bio row identity, exact-index submissions,
  PerturbHD metrics, Podman isolation, budgets, and the test-once bundle.
  Protected labels do not cross this grading boundary. Bio grading code imports
  this package directly; the former `execution/bio/evaluation/` compatibility
  package has been removed.
- `execution/tools/mcp.py` owns MCP server projection for every tool bridge;
  `execution/tools/mcp_content.py` validates shared inline text/image blocks.
  The external runtime content module re-exports these converters for compatibility.
- `execution/tools/bio/scientific.py` owns the STATE-facing ToolSpecs and typed
  executor. `environment/bio/environment.py` binds that executor to the shared
  `DefaultEnvironment` grant and budget policy.
- `trajectory/recorder.py` is the stable recording facade. Episode assembly,
  capture contracts, sinks, bounded sanitization, and typed replay live in
  focused `trajectory/_recorder/` modules.

### Robotics benchmark adapters

Each public benchmark entry maps RobotBackend tasks, observations and actions to
the corresponding pinned `vla_eval.benchmarks` class:

```text
execution/robotics/backends/
├── harness.py              # pinned-source loading, owner-thread lifecycle, legacy LIBERO alias
├── libero/
│   ├── __init__.py         # public LiberoBackend entry and compatibility exports
│   ├── episode.py          # upstream episode adaptation and recording
│   ├── observation.py      # observations, images, calibration and depth
│   ├── runtime.py          # source checks and upstream simulator construction
│   └── tasks.py            # task identity and validation
├── liberopro.py            # separate LIBERO-Pro entry reusing the libero package
├── robocasa/
│   ├── __init__.py         # public RoboCasaBackend and validation exports
│   ├── backend.py          # AlphaApollo contract mapping
│   ├── benchmark.py        # official OpenPI lifecycle over the upstream benchmark
│   └── scene.py            # source checks, observations and geometry
├── robomme.py              # RoboMME adapter and history contract
└── calvin.py               # CALVIN adapter and chain contract
```

The public imports `backends.libero.LiberoBackend`,
`backends.robocasa.RoboCasaBackend` and `backends.harness.HarnessBackend` remain
available. The package entry files preserve the public import surface; their
implementation modules own the behavior.

Domain modules retain task/source checks, recording and geometry without a
second simulator episode loop. Container and local workers use the public
harness adapters; the retired `--adapter native` option is rejected.
RoboCasa Direct and Agent recipes share the official OpenPI profile and model
adapter. CALVIN still requires a matching chain-aware model adapter.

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
