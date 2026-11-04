# Apollo refactor execution evidence

Coordination: [#626](https://github.com/tmlr-group/AlphaApollo/issues/626),
[execution plan](alpha-system-refactor-execution-plan-2026-11-03.md).

## Historical migration scope and candidate

- Baseline: `a7697092b32cbdef519597c76f1edda128c7b99e`.
- Historical migration branch: `refactor/626-continuous`; the work was subsequently merged. The current follow-up uses a separate candidate.
- Authorized work: the four-repository migration, applicable tests, and focused commits. Cross-repository dependencies and final publication are coordinated centrally.
- Classification: the complete migration is Class B because it changes public contracts, dependency ownership, execution identity and installation behavior. The user explicitly waived an independent human reviewer for this task and authorized skill-based review and correction; server requirements remain unchanged.
- Current authority: the [delivery record](alpha-system-refactor-delivery.md) records completed M2/package delivery; Core's [pre-server validation record](https://github.com/tmlr-group/AlphaCore/blob/main/docs/refactor/pre-server-validation.md) selects current artifacts and separates remaining preparation from incomplete M3 acceptance. The [phase audit](alpha-system-refactor-apollo-final-phase-audit.md) preserves the historical checks.

## P0: initial merged baseline (historical)

| Check | Status | Evidence / limitation |
| --- | --- | --- |
| Source and submodule identity | Recorded | Baseline above; VLA harness gitlink `5cf77e86884d3efa2a398c55343338dd6701c748`; verl gitlink `1876b06d0a3e4e71e06230be10af14492ca8a75b` |
| Python 3.10 / 3.13 CPU environments | 3.13 and 3.10 ready | Separate environments; `dev,bio`, build tooling and the pinned lightweight harness |
| Focused merged-boundary regression | Passed with explicit skip | 443 passed, 1 skipped (official AFlow checkout absent); generation, observation budgets, composition, workbench and optimization |
| Full non-Learning CPU suites | 3.13 baseline recorded; repairs in progress | 7,215 passed, 296 skipped, 20 failed. Eighteen child-PATH failures passed after environment correction. One VLA smoke requires the pinned OpenPI client. One real product-boundary violation is repaired below. 3.10 remains pending. |
| Browser and clean-wheel validation | Not run | Node 24, locked pnpm dependencies, installed Chrome and isolated wheel environment |
| Real local model lifecycle | Not run | Existing registered model artifacts must be verified before use |
| Linux/CUDA/Learning and real simulators | Not run | Separate platform gates; Mac CPU results do not establish these integrations |

All substantial checks use the shared local serialization/evidence runner. Its external records retain the command, candidate SHA and diff digest, environment and exit status. No unexecuted or skipped check is recorded as passing.

## Historical V3 integration work

At this pre-merge snapshot, the corrected runtime was `055ceab8594e7f474c895ec1d60296c1f2e925c8`, paired with Hebe `9a4b6e47f616461f4d5f6ff048a8dbc2333ddcac`. The [V3 review and evidence record](refactor-626-review/README.md) contains all six closed compatibility findings, the full Apollo matrices (7,546/95 on 3.10 and 7,536/105 on 3.13), installed Learning 359/1 plus direct DPO 55/0, 51 installation commands/12 adapters and eight protected cases. Both Hebe full matrices now pass. V3 P10 passed 17 fault/durability cases and the actual model run/resume. PR #648 was then a draft and corrected-main delivery was pending; both were subsequently completed as recorded in the current delivery navigation.

The inventoried ownership cuts, six service command forwards and canonical provider consumers are complete. The final candidate and actual combined checks are summarized in the [final phase audit](alpha-system-refactor-apollo-final-phase-audit.md); review, main integration and post-merge verification are separate delivery gates. The entries below preserve the chronological evidence, including historical candidate identities, failed checks and earlier pending states. Those historical states are not current installation instructions.

## Baseline repair and first public seams

The merged baseline imported Reasoning policy from Learning observability. The
shared event record now lives in `common.runtime_events`; the old Reasoning path
re-exports the same objects. No import guard was weakened. Four previously
unformatted RoboDojo files were formatted without behavior changes.

The first public execution seam is `alphaapollo.execution` (API version 1).
It accepts an explicit public problem and task identifier, delegates to the
existing Workflow engine, preserves full canonical trajectories and reports
recorded solver/verifier usage. Formal scoring, private task payloads, memory,
repetition and replay into a nonempty output directory are rejected. Import and
real fake-provider execution probes prohibit dataset preparation, Bio/formal
grading, Diana and Hebe imports. Failed and interrupted executions retain typed
errors and traverse the existing resource cleanup path.

Core consumption uses the frozen `060c09c8547b6430feb87a2a1acc8ff16a828f3e`
provider. File hashing and neutral marker scanning now forward to its canonical
implementation. Workbench reuse binds Core's actual version, origin and content
identity; historical records remain readable, while continuation after identity
changes requires an explicit existing setup transition. Online answer policy
remains in Apollo.

Initial public API and boundary checks: 27 passed. The wider first-seam check
passed 333 tests and exposed two process-test doubles that intercepted Core's
read-only Git identity probes as though they were workflow workers. Those doubles
now intercept only the intended worker command; worker-count assertions remain
unchanged. Regression rerun passed all 335 tests in 15.05 seconds, followed by passing schema export, compile, lint, format and diff checks. The Learning rollout test cannot collect
in the CPU environment because its package imports Torch; the separate Learning
profile remains a required gate.

Evidence labels: `p0-focused313`, `p0-full-cpu313`,
`p0-environment-rerun313`, `p0-boundary-fix313`, `p3-public-api313`,
`p1-p3-contracts313`, `p1-p3-contracts313-rerun`. Each external runner record retains exact commands,
source hashes, output and exit status. Dependency-only downloads may run while
source work continues; only checks with unchanged source qualify as acceptance
evidence. No phase is marked accepted yet.

## Canonical providers and workbench business facade

Apollo now packages only `alphaapollo*`. Its optimization extra installs the
independent Hebe distribution, and legacy optimizer extras forward to the same
owner. The adapter supplies Hebe's required explicit optimizer registry resolver.
Package/doctor checks verify each imported namespace against its own distribution;
base-only inference does not require Hebe or Diana. This establishes the source
cutover, not full optimizer or installation-order acceptance.

The removed pure Hebe implementation/tests have their canonical counterparts in
the standalone repository. Apollo-specific consumer coverage was retained under
`tests/applications/optimization`: configuration, Workflow controller, metering,
Combee reflection and GEPA engine integration. No consumer assertion was replaced
with a provider-only test. The standalone owner separately recorded its baseline
1,381 core tests; this is provider evidence, not an Apollo integration result.

Prepared-data core/I/O, AIME/custom preparation and formal integer scoring now
forward through optional Diana imports. Their original signatures and module
alias behavior remain available. AIME shell/config callers use Diana's canonical
preparation entry point. PerturbHD's owned-runner fingerprint now binds the actual
executing I/O SDK bytes, including a tamper check, rather than hashing an inert
forwarding shim. Its new runner identity deliberately requires regenerated
owned-run receipts; old receipts are not silently reclassified as current.

`alphaapollo.workbench.api` version 1 retains task services, approvals, history
and authorized projections. The HTTP layer uses `read_resource`,
`mutate_resource` and `validate_mutation_route`; unknown mutations are still
rejected before reading request bodies. Route parity compares the exact wire
bytes, including pre-encoded artifact projections. Authentication, framing and
static serving remain unchanged until the Core application consumes this API.

Validation on the unchanged candidate: **775 passed, 7 skipped** in 29.90 seconds
(`p3-p4-p8-contracts313-rerun`), covering optimization consumers, all data
preparation tests, graders, import boundaries, execution/gold isolation,
workbench facade/HTTP and installation helpers. Skips require official GEPA/AFlow
dependencies, licensed/explicitly granted scientific assets, initialized CALVIN
submodules or optional openpyxl. These remain open checks. Lint, formatting
(1,048 files) and diff checks passed (`p3-p4-p8-static313-rerun`). The first static
invocation lacked the environment's Ruff executable on PATH; the recorded rerun
uses the selected Python module explicitly. No gate was relaxed.

## Real optimization and trial deadlines

The real TextGrad 0.1.8 path now traverses the standalone Hebe registry, search
runner, optimizer and promotion controller, Apollo's native Workflow sampler and
evidence collector, and Diana's integer scorer. Only model responses are replaced.
The test observes three search executions, two promotion executions, all five
canonical trajectories, a changed prompt and strict score improvement before
candidate selection. Provider records and usage remain part of the result.

`sample_with_timeout` and collector `timeout_s` use an absolute `RunControl`
deadline. OpenAI chat/tokenization dispatch receives the remaining budget with
SDK retries disabled; owned circle-packing execution receives the same remaining
budget. Transport pools and existing Workflow resources close on failure.
Unsupported backends/environments are rejected before dispatch. Local-profile
identity admission now shares the deadline through cooperative artifact hashing,
server probes and local evidence subprocesses. These checks do not claim hard
interruption of arbitrary Python callbacks, blocked filesystem reads or remote
server computation; cleanup may require its existing bounded grace period.

Actual loopback tests stall the model endpoint and verify one physical request,
deadline failure and a closed HTTP pool for both sampler and collector. The
affected regression recorded 929 passes and seven explicit skips, with one
deadline exception expectation changed from `ValueError` to the now explicit
`TimeoutError` raised before tool dispatch. The focused rerun passed 18 tests,
retaining every container ownership/removal/cleanup assertion. Another 72 tests
passed for remaining-budget propagation and installation checks, together with
lint/format/diff checks. Evidence: `p4-real-optimizer-deadline313-rerun`,
`p4-deadline-fix313`, `p4-deadline-static-owned313`. TextGrad's exact dependency
installation changed the development environment's OpenAI version from 3.42.1
to 2.54.0; the recorded regression uses that actual environment.

Distribution checks distinguish repeated metadata discovery for the same owner
(checkout egg-info plus editable dist-info) from two distinct namespace owners.
The latter still fails, and resolved import origins remain mandatory.

## First broader dataset and independent GUI cutover

CSV, search/research preparation, AlgoTune/ALE/Horizon loaders and the Horizon
qualification resource now belong to Diana. Apollo's legacy leaf modules alias
the actual canonical module objects, preserving class identity and monkeypatch
compatibility. Native Math consumers and current preparation examples use the
canonical public SDK. Workflow recipe composition stays in Apollo. The old
Math recipe command still returns its migration error and exit status.

The installed Core GUI now owns HTTP/auth/framing, assets and the launcher.
Apollo's legacy Python launcher/HTTP imports are thin forwards. The duplicate
frontend source, lockfile and browser suite were removed after the Core owner
ran its independent Python/browser and installed-service checks. Apollo retains
one small `frontend/live.mjs` command forward for existing Mac acceptance scripts;
its README explains canonical source selection. Registry and state paths remain
unchanged. Recovery binds the GUI package's actual files/RECORD and refuses
continuation after either GUI or Core identity changes.

Combined regression (`p7-p8-canonical-consumers313`) recorded 941 passes,
19 explicit external/backend skips and one correctly detected stale PerturbHD
runner pin: the newer Diana SDK changed dependency error messages in the hashed
I/O module. Rebinding the runner to those actual bytes passed the 27-test focused
rerun (`p7-sdk-pin-alias313`), including its tamper guard, canonical alias identity,
Math CLI migration and legacy GUI launcher. Lint/format and dependency checks
passed. This validates the specific ownership cut; full Python-version, combined
wheel-order and platform acceptance remain open.

## Local-profile admission deadlines

Local model identity verification now forwards the same absolute trial deadline
to Core's chunked hashing, the optional `/props` request, and the Git/sysctl
evidence probes. Approved Python admission also bounds Docker inspection and
container creation by the remaining task budget; forced cleanup retains its
existing five-second grace period. A deadline failure disables further dispatch
without weakening model checksum, manifest, approval or cleanup checks.

The affected regression passed 94 tests in 14.28 seconds, including an actual
stalled loopback properties endpoint, owned sleeping child processes, an expired
deadline before artifact opening, successful bounded local-profile sampling,
HTTP pool closure and approved-container lifecycle behavior. Evidence label:
`p4-local-profile-deadline313-verified`. Earlier attempts recorded one incorrect
test path and fixture-contract mistakes (prompt references and explicit scoring);
those attempts remain in the evidence directory and are not passing checks.
The macOS project-file permission interruption was resolved before this run.
These cooperative deadlines cannot interrupt an already blocked filesystem
operation or certify that a remote server stopped its computation.

## Core environment contract consumers

Artifact records, generic robot schemas/protocols, image orientation, geometry
and initial-state reading now resolve to the exact Core module objects. Source
discovery delegates to Core while keeping Apollo's historical `third_party`
fallback and legacy environment variable. The standard-library container
bootstrap still carries its unchanged version metadata snapshot until that CLI
moves; a consumer check requires equality with the canonical Core manifest.

STATE model/runtime binding classes and inference receipts use Core identities.
The receipt compatibility wrapper retains Apollo's historical seed/checkpoint
defaults, while the shared provider requires explicit policy inputs. Public
mapping classes and loading resolve lazily to Diana; generic STATE and robot
imports do not require Diana or Hebe. Bio's public facade is lazy to preserve
that optional dependency boundary.

The affected consumer suite passed 1,164 tests with 28 explicit simulator,
licensed-data or live-model skips in 9.93 seconds. Evidence label:
`p6-environment-contracts313-verified`. Earlier failures exposed the Bio eager
import and stdlib bootstrap coupling; both were repaired without weakening
their acceptance tests. The existing JSON schema snapshot gate remains part
of final candidate validation and passed on this cut, together with lint,
format and diff checks (`p6-environment-static313-verified`).

## Native execution port for training migration

`alphaapollo.native_runtime` exposes version 1 of the existing native execution
objects and the exact generation/environment/artifact contracts consumed by the
current rollout collector. Imports are lazy. It adds no runner, optimizer or
training lifecycle: Apollo owns episode execution and cleanup; the trainer owns
its injected backend, environment pools and workers. This makes the remaining
native collector/trainer transfer to Hebe possible without substituting the
different Diana-sampled training path.

The native runtime, failure/cancellation cleanup and injected verl-server
contracts passed 95 tests (`p9-native-public-api313-rerun`). The new port also
checks cold import isolation and execution through the public reexports.
Training migration and native GPU acceptance remain open.


## Canonical formal scoring and Bio consumers

The legacy formal base, exact/environment registry and symbolic modules now
resolve to Diana's exact provider objects. Bio grading and preparation, including
PerturbHD and protected evaluator construction, use the same canonical owner.
Package facades retain their legacy module lookup paths so nested imports cannot
load duplicate classes under a second namespace. Apollo execution and workflow
consumers import the canonical selected provider; ordinary execution still keeps
formal grading optional. Online declared-answer and Math consensus policies stay
in Apollo. Generated schema/resource compatibility snapshots remain checked.

The legacy symbolic entry now executes Diana's versioned safe mathematical AST
policy (`apollo.math_expression.v2`). Its consumer test proves a programming
payload cannot create an owned canary file and remains unscoreable, while unknown
symbolic functions still compare correctly. The canonical image/bundle provider
measures its own executing files rather than reusing Apollo's transitional pin.

The broad affected run recorded 3,102 passes, 222 explicit external/backend
skips and four failures (`p7-formal-bio-consumers313`). Three failures were stale
consumer tests for the earlier lazy prepared-reader and AIME CLI migrations;
the corrected same-behavior assertions and provider identities passed 14 focused
cases (`p7-formal-bio-compatibility313`). The remaining VLABench test records the
known baseline missing `openpi_client` dependency in the Python 3.13 profile; it
is still a required Python 3.10 optional-profile gate, not an added skip. Lint,
format and schema snapshots passed (`p7-formal-bio-forward-static313`).


## Robotics preparation and benchmark protocol ownership

All robotics preparers and their private dataset helpers now forward to Diana.
LIBERO catalog/horizon/asset metadata rules, RoboCasa campaign revisions, RoboDojo
formal panel and memory catalogs, and VLABench track readers have one canonical
Diana owner. Apollo retains source and asset verification during runtime, scene
creation, episode execution, initial-state loading and cleanup. Mixed runtime
modules import the exact canonical rule functions and exception classes. The
backend facade is lazy so selecting a generic fake/remote backend does not import
Diana. Existing JSON schema and catalog files remain compatibility snapshots.

Preparation source discovery now follows Diana's checkout default; existing
workspaces should set the documented absolute `ALPHACORE_ROBOTICS_SOURCES` or
retained `ALPHAAPOLLO_ROBOTICS_SOURCES`. Runtime source discovery still retains
Apollo's checkout default. No canonical provider global is mutated to change
that behavior.

The affected robotics preparation, runtime, reasoning, exact-identity and public
execution regression passed 939 tests with 26 explicit official-checkout or
simulator skips in 6.73 seconds (`p7-robotics-canonical-consumers313`). This covers
real shared evaluator contracts with fake physics and preserves the separate
OpenPI optional-profile gate; it does not certify simulator or GPU execution.


## P1 accepted: actual installed dual-consumer foundation slice

Root verified the frozen Core `7aad345`, Apollo `5ff2b218`, and Diana `31d60d39`
wheels in an installed-only Python 3.13 environment. Apollo local-model identity
used an actual loopback `/props` endpoint; Diana's Harbor artifact adapter used
the identical Core hash function. Empty, one-byte and 1,048,593-byte artifacts,
file sizes, missing/unreadable files and mismatch refusal passed. All three wheel
RECORDs and actual import origins were measured. A separate Python 3.12 Core-only
wheel environment passed 42 foundation tests without Apollo, Diana or Hebe.

The limited compatibility entry is `626-core-hash-20261104`. Hebe did not
participate, and this does not establish a complete four-repository combination
or close other phase/platform gates. Evidence: `installed-dual-consumer`,
`independent-foundation-wheel-provisioned`, and the measured
`.refactor/evidence/core/dual-consumer-7aad345.json` record.


## Shared generation transport consumption

Generation request/response, sampling and provenance records, capability checks,
stream decoding, and injected verl/Codex transports now resolve to the exact
Core modules. Apollo's OpenAI compatibility class is a thin Core subclass that
selects the existing Apollo local-profile policy. Local tool allowlists, resource
ceilings, response admission and workflow composition remain Apollo-owned. A
Core caller must supply a complete explicit profile policy before creating a
client; the Apollo facade refuses replacement of its selected local policy.

The public native runtime port additionally exposes the exact canonical
`GenerationBackend`, `BackendCapabilities`, `Provenance` and `ToolCall` objects
needed by training consumers to implement injected backends. API version 1 and
execution lifecycle remain unchanged. The generation facade is lazy to preserve
the existing standard-library-only OpenPI serving bootstrap (`python -I -S`).

Core source and independent installed optional-SDK tests passed 120 cases each.
Its base-only wheel also passed 115 cases with five explicit missing-SDK skips,
and RECORD/origin measurement proved no Apollo, Diana, Hebe, Torch, Ray, verl or
OpenAI installation was required. Apollo's affected generation, native runtime,
public execution and optimization suite passed 1,140 tests with 16 explicit
external/profile skips (`p6-generation-core-consumers313-verified`). The prior
failed run found the eager parent import that blocked stdlib serving help; the
existing guard was preserved and the facade repaired. VLA adapters/serving and
remaining tools, sandbox and memory mechanisms are separate open P6 slices.


## Exact OpenPI optional profile on Python 3.10

The original missing OpenPI dependency gate now passes in the isolated Python
3.10 profile with the exact configured `openpi-client` commit
`15a9616a00943ada6c20a0f158e3adb39df2ccac`, NumPy 1.26.4 and dm-tree 0.1.10.
All 201 generation/VLA, workflow VLABench and harness checks passed without skips
(`p0-exact-openpi310`, 22.74 seconds, candidate `c2478a0f`). These checks exercise
the actual pinned image-transform implementation and direct CLI path with fake
physics; they do not establish simulator or GPU execution. The Python 3.13
profile does not satisfy that pinned client's NumPy constraint, so its optional
profile is not substituted for this verified Python 3.10 environment.

## Native and HF training ownership

Apollo's native rollout contracts, capture adapters, reward attribution,
collectors, trainer and task runner now resolve to the canonical Hebe modules.
The HF worker/task runner similarly resolve to Hebe, whose model execution is
Core-owned. Historical class names are same-object aliases. Apollo continues to
own the public native execution port, environment/trajectory capture and recipe
composition; the training algorithms have no second Apollo implementation.

Legacy on-policy launchers call the Core command applications. Explicit relative
Hydra config paths remain anchored to the old Apollo module directory, and argv
is restored on failure. Existing YAML files remain compatibility snapshots;
normal command execution consumes Hebe's packaged recipes. Canonical Hebe also
provides an `alphaapollo_on_policy` defaults alias for existing custom recipe
inheritance, with all settings in `native_on_policy`.

The base-only compatibility run passed 22 tests. The real pinned Torch/verl CPU
profile passed 173 existing/native/HF/adapter tests; four example recipe failures
identified the missing inherited config name. After the provider alias fix,
all five affected default/example recipe checks passed. Evidence labels are
`p9-native-base-contracts310-verified`, `p9-native-legacy-learning-cpu`, and
`p9-native-legacy-recipes-verified`. GPU training remains a separate gate.
Off-policy, pretraining and remaining command presentation are subsequent slices.

## Core tool and sandbox consumers

Tool invocation/response records, strict schema validation, bounded output,
process-group cleanup and local/Docker/Podman transports now use Core's exact
types and implementation modules. Apollo retains its tool catalog, named
sandbox profiles, approved execution admission and lifecycle default selection.
The optional Core provider has no implicit tool catalog or selected profile.

Against the frozen combined Core `3ee2c0fe` wheel, the execution, environment and
reasoning consumer regression passed 3,535 tests with 72 explicit optional or
external skips in 102 seconds (`p6-tools-sandbox-consumers313`). No failure was
suppressed and the source fingerprint stayed unchanged throughout the run.
Core's independent installed provider profile separately passed 144 tests with
only Core, Pydantic and pytest. Real container image execution remains a separate
gate. The later slices below complete file/shell/CAS and HTTP/PDF/MCP ownership.

## Off-policy and pretraining ownership

Legacy DPO, paired preference data/reference helpers and modular Megatron
components now resolve to the canonical Hebe implementations. Core owns the
off-policy, pretraining, mapping and parity command parsers. Historical module
paths remain compatibility aliases; explicit custom Hydra paths retain their
original anchor and namespace. Packaged recipe overrides translate only the old
training keys. Canonical Hebe rejects conflicting duplicate namespaces and never
silently dispatches legacy DPO configuration to SFT.

The CPU consumer suite passed 90 tests with one explicit missing Megatron bridge
skip (`p9-offpolicy-legacy-cpu-verified`). The initial run exposed old fixtures
without required model/data identity and with mutable reference revisions; the
fixtures now use valid explicit inputs and added rejection checks preserve the
stricter provider boundary. The pinned verl no longer contains `recipe.spin`.
The four mathematical comparisons use the already captured official SPIN
float64 losses and gradients from revision `81d782765e6ddcd3d0371d64acee3a1d5645ef73`,
with source hash/provenance in `tests/learning/off_policy/fixtures/spin_dpo_vectors.json`.
They compare the canonical provider and do not regenerate expected values from it.

The old unused `--converter` and blocked `--load-hf` training flags fail before
optional training imports with an explicit conversion-command explanation.
Reference preparation adopts Hebe's immutable remote revision, guarded model
loading and default truncation rejection. Existing cache identities must be
recomputed under that canonical contract. No native GPU/distributed training,
checkpoint load or Megatron bridge availability is claimed by the CPU checks.

## Core Bash, workspace files and artifact storage

Bash execution, workspace file workers and the content-addressed artifact store
now resolve to Core's exact implementation objects, including the public native
training facade's `ArtifactStore`. Apollo retains Python compatibility behavior,
workspace lifecycle selection and artifact retention policy. The affected tool,
workspace and environment consumers passed 1,443 tests with 16 explicit optional
skips against combined Core `3e1e5be7` (`p6-file-cas-consumers313`). Independent
Core-only installed verification passed all 52 provider cases and verified wheel
RECORD/origins. The next recorded slice covers HTTP/PDF/MCP.

## Core HTTP, PDF, media and MCP consumers

Public HTTP/PDF workers and model-media bounds/validation now use Core. MCP
registration and serial dispatch use its explicit catalog and mandatory result
projector. Apollo continues to select tools, truncate its own observation type
and supply deterministic failure guidance; remote observations retain their own
projection. Legacy direct worker paths remain executable forwards.

The broad consumer check passed 1,997 cases with 25 explicit optional skips.
Two cancellation tests initially instrumented the old module's private helper
instead of its new Core owner. After updating that instrumentation, both actual
MCP cancellation cases passed with their original assertions: an in-flight
request completes, while a cancelled queued request is discarded. Evidence is
`p6-web-mcp-consumers313` and `p6-web-mcp-cancellation-owner313`. The frozen Core
transport wheel separately passed all 55 independent source and installed tests.


### P6 workspace mechanisms and isolated launch bootstrap

Apollo workspace lease and snapshot modules now alias the canonical Core providers.
The consumer gate passed 61 cases, including safe symlink restore, the Python 3.10
archive fallback and environment lifecycle. Evidence: `20261103T211211022635Z-p6-workspace-bootstrap-consumers313`.
A narrow installed-package bootstrap supports explicit `python -I -S` entry points:
it considers only the current interpreter installation, leaves `sys.path` unchanged,
and refuses missing packages rather than searching sibling source trees.
The three subprocess bootstrap cases passed in that gate.

### P8 serving and container operation seams

Six remaining service entry modules now expose versioned parser-free operations:
OpenPI, RoboDojo policy, SAM3, Bio MCP, STATE image verification, and robotics
container invocation. The paired Core presentation modules preserve the existing CLI flags. OpenPI validates public options before loading;
RoboDojo retains loopback-only admission and checkpoint rehash; Bio MCP retains
owned bridge cleanup; container requests reject unsupported combinations before
acquisition. The focused existing and new consumer gate passed 115 cases without
loading a model or starting an image build. Evidence:
`20261103T212104895036Z-p8-serving-public-operations313`.

### Final Core support mechanisms and independent command consumers

VLA records and bounded OpenPI transport, HTML extraction, robot RPC, image
encoding and recording now resolve to their canonical Core implementations.
Apollo retains accepted OpenPI revisions and validates provenance through
explicit callbacks. Six service/container commands forward to the independent
Core CLI; direct `-I -S` container entry points supply their own versioned public
operation facade and load only the current interpreter's installed package.
The independent command extra is explicit, and development profiles include it.

The final Core `f05c1dea` / CLI `6597211f` consumer gate passed 213 cases;
eight launcher fixture failures exposed copied standalone Python binaries that
could not locate their standard library. The temporary environments now use
symlinks, and all 17 real isolated launcher/setup cases passed, without skips.
This includes pinned-source provenance rejection, ambient import shadow refusal,
missing or incompatible CLI rejection, and an explicitly supplied local wheel.
The setup script never falls back to a package index for the Core CLI. Its
version/contract checks supplement, rather than replace, the combination
manifest's artifact hash verification. Evidence:
`20261103T214959006630Z-p6-p8-final-mechanism-serving310-verified` and
`20261103T215044760760Z-p8-openpi-launcher-real-isolated310`.

The earlier actual OpenPI client/runtime gate passed 319 cases and exposed one
isolated container bootstrap failure; that case and explicit operation dispatch
now pass. The pinned OpenPI source was initialized from the reviewed local
cache; no model/JAX/GPU installation or server execution is claimed.

### Remaining Apollo ownership after the mechanical extractions

The following remaining modules are application operations or policies, rather
than duplicate implementations of the migrated generic providers:

- `common/execution/tools/gateway.py` authorizes Apollo actors, execution modes,
  tool grants, workspace paths and timeout requirements before acquisition.
  `common/execution/_session/` borrows generic backends within an Apollo episode
  and composes the application catalog, budgets and artifact lifecycle. Core owns
  the backend protocols, subprocess/container execution, tool request/record
  types, explicit registry and cancellation mechanisms.
- `common/execution/_workspace/export.py` selects Apollo run paths and retention,
  and gathers the solve's trajectory and result-package references. The verifier
  module controls verifier workspace policy. Core owns content-addressed stores,
  deterministic snapshots, explicit leases and bounded storage primitives.
- `common/execution/robotics/backends/` and `common/generation/vla/adapters/`
  connect declared benchmark environments, harness revisions, observation/action
  layouts, task protocols and application evidence. They remain optional runtime
  integration/composition in Apollo. Core owns neutral robotics types,
  orientation/geometry/source mechanisms, VLA contracts, bounded transport,
  generic robot RPC, image encoding and recording;
  Diana owns formal panel/catalog/track rules and dataset preparation.
- `common/execution/robotics/containers.py` chooses application image recipes,
  source pins, environment assets and run policy. Its public invocation executes
  the existing build/run operations. Core CLI owns its argument parsing and
  rendering. The six serving command modules similarly retain model identity,
  scientific tool grants and actual service operations behind versioned APIs.
- `common/generation/vla/openpi.py` retains accepted source revisions and the
  application provenance envelope. Core's bounded client requires explicit
  identity validators and owns connection, timeout and cleanup behavior.
- `reasoning/runtime/external/bridge/mcp_server.py`,
  `common/execution/robotics/backends/robodojo/worker.py` and Bio `state_worker.py`
  are private child-process protocol entry points. Their arguments carry
  application-owned worker configuration rather than user presentation flows.
  `_schema_export.py` is a developer artifact-generation entry point. These are
  recorded exceptions to the user-facing CLI migration, not extra public CLIs.

The legacy import and command paths are compatibility forwards. New consumers
should use the owning public packages. This inventory does not certify native
GPU training, real simulator execution or scientific model effectiveness on a
Mac CPU; those remain separately recorded platform acceptance gates.

## Final matrix corrections and retained failures

The first complete post-migration CPU matrix ran against delivery commit
`3cdacfc33cb04876aff17ca0757cfd7e30611a1d`. Python 3.10 recorded 7,502 passed,
96 skipped and 21 failed; Python 3.13 recorded 7,501 passed, 104 skipped and
14 failed. Their unmodified logs remain in `20261103T220354165560Z-final-full-cpu-collection-fixed-310`
and `20261103T221428572291Z-final-full-cpu-collection-fixed-313`.

The corrections preserve behavioral assertions:

- The copied OpenPI service folder is a supported installation layout. Its
  parser now imports the installed Core CLI directly, consulting Apollo's
  installed-only bootstrap only for an original direct `-S` launch. Actual
  copied-folder import-origin/GPU-preflight and direct `-I -S` help tests cover
  both layouts. Neither path discovers sibling checkouts.
- The full development/test profile now declares TextGrad 0.1.8, which the real
  improvement-loop tests already execute. The thirteen missing-provider
  failures on Python 3.10 were resolved by installing that declared provider,
  not by replacing the optimizer or skipping the loop.
- Real OpenAI SDK 2.54 HTTP tokenization revealed a Core result-type compatibility
  defect that the earlier SDK 3.44 profile did not expose. Core revision
  `5017f632da3a11f83ef65b4330500c98278b0898` uses the SDK-supported object result
  type and then validates the response dictionary/fields. Its actual SDK 2.54
  and 3.44 checks run on both supported Python versions; Apollo reruns its real
  HTTP tokenization contracts with the corrected installed wheel.
- Architecture checks now recognize exact reviewed module forwards rather than
  demanding the removed duplicate providers. The Hebe forwarding manifest names
  61 files and 62 canonical targets and checks finite AST shapes. Runtime
  Common/Reasoning/Workflow/native-runtime imports remain forbidden. Additional
  imports or executable policy in a forwarding module are explicitly rejected.
- The PerturbHD CLI test patches the public canonical Diana operation. Its
  argument refusal and provenance override assertions remain unchanged.
- The VLABench native-client integration explicitly requires
  `openpi_client.image_tools`. Its actual pinned client passed on Python 3.10.
  That client requires NumPy below 2, so Python 3.13 does not claim this optional
  native-client profile; the skipped case is documented rather than installing
  an incompatible numerical stack. All outcome assertions remain in the test.

The final installed CPU learning profile separately passed 356 cases, with one
explicit unavailable Megatron bridge skip, before these corrections. It used the
actual pinned verl/Torch/Transformers profile and exact installed Alpha wheels;
no source-only replacement was used for the training providers.

The corrected focused suites each passed 327 tests with two explicit skips on
Python 3.10 and 3.13, with source fingerprints unchanged. Evidence labels:
`final-corrections-310` and `final-corrections-313`. Ruff checks and formatting
(1,072 files), schema snapshots and bytecode compilation also passed. The full
CPU matrices will be repeated against the frozen corrected candidate before
claiming their final acceptance.

## Historical V2 corrected candidate and phase audit

The frozen runtime `708854d7a25a8f9eee02d1e84e3db0be8b7ea7bf` passed the
complete non-Learning CPU suites: Python 3.10 **7,520 passed / 95 skipped**;
Python 3.13 **7,511 passed / 104 skipped**, with zero failures and unchanged
source fingerprints. Exact V2 installed Learning separately passed **356 / 1**.
The final [phase audit](alpha-system-refactor-apollo-final-phase-audit.md) records
the exact artifacts, installed six-package proof, real model/browser/control
checks, corrected failures and remaining platform boundaries. At that historical checkpoint the plan
accepted 11 of 12 engineering phases within local M2 and P11 delivery was open.
M3 native/quality acceptance remains separate and incomplete. These documentation-only
updates do not alter the frozen runtime wheel.

## Historical review-corrected V3 candidate

The six substantive review findings, exact corrections and independent repair
reviews are now preserved in [the consolidated review](refactor-626-review/final-skill-review.md).
Apollo `055ceab8` and Hebe `9a4b6e47` replaced the V2 artifacts for that candidate acceptance;
Core `5017f632`, CLI `6597211f`, GUI `678b8894` and Diana `2d41e330` remain exact. The [portable index](refactor-626-review/evidence-index.json)
records all six wheel hashes and original evidence hashes.

Both complete Apollo non-Learning matrices passed with unchanged clean source:
3.10 **7,546 passed / 95 skipped**, and 3.13 **7,536 passed / 105 skipped**.
The extra 3.13 skip is the new actual-Torch STATE case in a profile without Torch;
its separate real-Torch copied-context witness passed. Exact installed Learning
and Generation passed **359 / 1**, and direct DPO separately passed **55 / 0**.
Six-package audits passed all **51 commands / 12 adapter cases**, and the isolated
protected profile passed **eight cases** with Apollo and Torch absent. The actual
small robotics image restored all 988 provider wheel members after corruption,
then passed imports, PNG, dependency and six legacy-help checks. These do not
claim official simulator or scientific-image qualification.

Hebe's complete source suites at `9a4b6e47` passed **3,070 / 78** on 3.10 and
**2,972 / 94** on 3.13, with frozen installed V3 peers. V3 P10 passed 17 fault/durability cases and a real Qwen3-4B run/resume
(11 initial dispatches, zero on resume; zero-score tie, no quality improvement).
At that snapshot, ordinary corrected-main/post-main delivery was pending. The GitHub App
authorized all four repositories and [then-draft PR #648](https://github.com/tmlr-group/AlphaApollo/pull/648)
existed. The task-specific human-review waiver is recorded; no server protection
or required check is bypassed. Earlier provider-main and V2 receipts remain
historical evidence rather than proof of the new corrected pair.
