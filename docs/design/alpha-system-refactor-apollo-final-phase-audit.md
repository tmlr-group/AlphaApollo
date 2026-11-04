# Issue 626 Apollo final phase audit

This preserves the Apollo owner's V3 engineering assessment. For current artifact
selection and completed delivery, use the [delivery record](alpha-system-refactor-delivery.md)
and Core's [pre-server validation record](https://github.com/tmlr-group/AlphaCore/blob/main/docs/refactor/pre-server-validation.md). Historical pending states below
are not current installation instructions. AlphaCore maintains
the canonical [four-repository compatibility register](https://github.com/tmlr-group/AlphaCore/blob/main/docs/development/compatibility.md#626-mac-review-corrections-20261104) and overall release decision.
M2 covers existing ownership migration and the supported local engineering paths;
M3 covers the required native platforms, models and scientific assets. CPU passes,
explicit platform refusal and Docker alternatives do not establish M3 acceptance.
The six substantive review findings are repaired and independently re-reviewed. V3 local engineering checks passed; their later integration is recorded by the current delivery page.

The reviewed V3 runtime was `055ceab8594e7f474c895ec1d60296c1f2e925c8`;
its wheel SHA256 is `3c81712f1a03d9098abc28c4e7d35d5d7886e812fe38ebaf0b8a0880ce9daaff`.
It pairs with Hebe `9a4b6e47f616461f4d5f6ff048a8dbc2333ddcac`, Core `5017f632`,
CLI `6597211f`, GUI `678b8894` and Diana `2d41e330`. The [V3 review record](refactor-626-review/README.md)
and [artifact/evidence index](refactor-626-review/evidence-index.json) bind the
six exact V3 artifacts, closed review findings and their checks. V2 results below
remain historical; documentation-only commits do not change runtime identities.

Both corrected Apollo matrices passed: **7,546/95** on Python 3.10 and
**7,536/105** on 3.13 (passed/skipped, zero failures). Installed Learning/Generation
passed **359/1**, direct DPO **55/0**, the six-wheel audit **51 commands/12 adapter
cases**, and the protected profile **8/0**. The new 3.13 STATE skip is an absent
Torch prerequisite; a separate actual CPU Torch copied-context witness passed.
Both Hebe full source matrices passed at `9a4b6e47`: **3,070/78** and **2,972/94**.
V3 P10 passed 17 fault/durability cases and the actual model run/resume
(11 initial dispatches, zero on resume; zero-score tie, no quality improvement).
At that V3 snapshot, corrected-main/post-main acceptance was pending and PR #648 was a draft;
the explicit task waiver removes the human-review wait, not server requirements.

## Historical V3 phase recommendation

| Phase | Apollo M2 recommendation | Boundary of the evidence |
| --- | --- | --- |
| P0 | Accept the isolated baseline, defect attribution and corrected local profiles | The initial 7,215-pass/296-skip/20-failure baseline and subsequent failed final matrices remain recorded; final supported CPU results appear below. |
| P2 | Accept public inference and the dependency direction | Pure inference excludes formal/data/Hebe imports. Public-input in-process execution is not protected filesystem isolation; strict isolation requests are rejected. |
| P3 | Accept the migrated AIME consumer and public execution adapter | Real Workflow/tool traces, cancellation, replay and canonical evidence passed. Diana's 12 real attempts were incorrect, so no quality-success claim is made. |
| P4 | Accept standalone Hebe ownership and actual optimizer consumption | Explicit resolver, immutable identity, forged-source refusal, both installation orders and real TextGrad/AFlow consumers passed. Version equality alone is insufficient. |
| P6 | Accept the inventoried reusable mechanisms and canonical consumers | Generation, execution, tools, storage, memory, workspace and environment mechanisms moved with exact aliases and independent/provider-consumer tests. Application admission and composition remain Apollo-owned. |
| P7 | Accept the existing dataset and formal-provider consumer cuts | Diana owns preparation/formal/Bio/robotics providers and resources. Online declared/equivalence policy remains Apollo. Secured formal symbolic parsing belongs to Diana. |
| P8 | Accept inventoried user command/browser ownership and supported legacy calls | Core apps own parsers, HTTP/static serving and browser assets. Actual installed CLI/browser/model lifecycle/control/conversation checks passed; private workers/developer entries remain explicit exceptions. |
| P9 | Accept existing training ownership and tested CPU contracts | Hebe owns native rollout/collectors/trainers, HF adapters, DPO/SFT and Megatron providers; Core owns generic mechanisms/launchers. CUDA/distributed/native Megatron execution remains M3. |
| P10 | Accept durable improvement and explicit loading/recovery on V3 | V3 installed 17 fault/durability cases and actual local-model tie retention/fresh-process resume passed. This is execution/retention acceptance, not quality improvement. |

P1's initial limited dual-consumer acceptance, P5's formal-provider ownership,
and P11's shared governance/delivery decisions have their canonical owner records.
This recommendation does not claim that all twelve system phases or native
backends are fully accepted.

## Ownership and preserved interfaces

`alphaapollo.execution` API version 1 accepts public task ID/problem and calls the
existing Workflow engine. It returns canonical trajectory/workflow records and
preserves cancellation, partial evidence and owned cleanup. No second runner was
introduced. `alphaapollo.native_runtime` is the optional versioned training port.
`alphaapollo.workbench.api` retains authorization, persistence and business
projections; Core GUI uses that public API. Apollo no longer packages `alphahebe`.

Core owns reusable generation/process/container mechanisms, tool records and
dispatch, Bash/files/CAS, HTTP/PDF/media/MCP, memory, atomic/bounded storage,
workspace leases/snapshots, environment records, VLA transport, HTML extraction
and robot RPC/imaging/recording. Exact legacy module/class aliases preserve
identity and monkeypatch ownership. Canonical resources ship with their owners.
Diana owns the public prepared-data SDK, private/formal evaluation, benchmark
protocols and scientific provider resources. Hebe owns optimization/training,
selection, artifact history and durable improvement storage.

The following remain intentional Apollo application responsibilities:

- `common/execution/tools/gateway.py` and `_session/`: actor/grant admission,
  catalogs, episode budgets and artifact lifecycle; Core receives explicit inputs.
- `_workspace/export.py` and verifier composition: selected run paths, evidence
  export, retention and admission policy.
- Environment-specific robotics backends and VLA adapters: reviewed harness pins,
  observation/action layout, episode evidence and body/pose controller admission.
- OpenPI accepted revisions/provenance envelopes, container catalogs and service
  operations; Core transport requires explicit validators and fails closed.
- External bridge MCP server, RoboDojo worker and Bio STATE worker: private
  child-process protocols. `_schema_export.py` is a development artifact tool.
  These are not public presentation parsers awaiting migration.

## Historical V2 local and installed validation

The following table records Apollo `708854d7` / Hebe `e727c2f1`. It is preserved unchanged as
historical validation and does not claim execution on the corrected V3 pair.

| Check | Observed result | Retained evidence under `.refactor/evidence/` |
| --- | --- | --- |
| Python 3.10 full non-Learning suite | 7,520 passed, 95 explicit skips, zero failures; 408.18 seconds | `apollo/20261103T223208618336Z-final-corrected-full-cpu310` |
| Python 3.13 full non-Learning suite | 7,511 passed, 104 explicit skips, zero failures; 449.34 seconds | `apollo/20261103T224244813335Z-final-corrected-full-cpu313` |
| Actual installed V2 Learning CPU profile, Python 3.12 | 356 passed, one unavailable Megatron bridge skip; 20.23 seconds | `apollo/20261103T224209369749Z-final-v2-installed-learning-cpu312` |
| Corrected compatibility/P10/SDK focused suites | 327 passed and two explicit skips on each Python version | `apollo/20261103T222725816618Z-final-corrections-310`; `apollo/20261103T222903842328Z-final-corrections-313` |
| Six independent environments and both six-wheel installation orders | All 51 audit commands passed; six frozen Diana adapter cases per order, 12 executions and zero skips | `final-six-wheel-audit-v2-host/README.md` and `report.json` |
| Final rebuilt wheel, base API and installed workbench | Passed in 14.927 seconds; all 712 uncompressed members match the approved artifact | `apollo-package-v2/README.md`; `apollo-package/20261103T223824813423Z-v2-provider-wheel-web-and-base` |
| Installed durable promotion/failure matrix | Passed in 55.305 seconds | `apollo-loop/20261103T223325085946Z-v2-six-wheel-fault-promotion` |
| Actual local Qwen3-4B improvement/resume | Passed in 36.399 seconds; eleven initial dispatches, zero resumed dispatches; zero-score tie retained the incumbent | `apollo-loop/20261103T223325105724Z-v2-six-wheel-real-local-model` |
| Real two-model lifecycle | Load/infer/sleep/wake/settings/unload/reload passed in 43.605 seconds; owned services stopped | `apps-final/20261103T223325120307Z-managed-two-model-lifecycle` |
| Actual Core CLI and browser Run | Passed with local 0.5B model in 4.304 seconds | `apps-final/20261103T223751577545Z-v2-local-cli-browser-run` |
| Installed evaluation GUI restart/reopen | Actual browser gate passed in 20.933 seconds | `gui-final/20261103T223751566421Z-v2-installed-dashboard-browser-restart` |
| Actual Qwen3-4B control and conversations | Stop/Deny/Allow, four conversation tasks, exact history and no-extra-call restart passed; owned processes exited zero | `hebe-gui/20261103T223923034910Z-final-v2-real-control-conversations` |

The live Stop journey preserves backend execution and descendant-cleanup status
as unknown where it has no proof. A stopped UI/job does not establish that remote
computation or every descendant has terminated.

The full CPU commands were `python -m pytest -q -ra --ignore=tests/learning tests`,
with the selected environment and Node 24 on PATH; the Python 3.13 full run
also selected the verified official AFlow checkout. Source fingerprints remained
unchanged throughout accepted checks. The V2 Learning harness started with
`python -I`, verified five Alpha namespaces under the selected environment's
`site-packages`, and checked those origins again after pytest. Actual pinned verl,
Torch 2.15 and Transformers 5.10.4 remained unchanged. Dependency checking passed
all 126 installed packages; an initial tool-cache permission error is retained
separately from the successful task-owned-cache retry.

The six-package audit verified exact wheel/RECORD bytes, unique namespace
ownership, dependency consistency, trusted Diana identity, actual Apollo/Diana
Core hash consumers and pure execution imports. Its first inherited tool-sandbox
run refused a local socket; the unchanged host retry passed in new environments.
The rebuilt wheel's raw ZIP hash differs because of archive metadata, but every
uncompressed package/metadata/RECORD member matched the approved wheel. No
editable Alpha distribution or sibling-source fallback was accepted.

The official AFlow consumer separately passed on both Python versions using the
clean reviewed checkout `3f457218fc716093fe53f6df8a5d5e6379d66346` (labels
`final-official-aflow-consumer310` and `final-official-aflow-consumer313`). It uses
the actual official optimizer with a deterministic injected LLM and retains the
source-digest, trial and selection assertions. It is not live-model quality proof.

Ruff checks, formatting of 1,072 files, schema snapshot verification, bytecode
compilation and whitespace checks passed. The independent installer exercised
15 bounded offline artifact/resolver cases plus two existing failure contracts.
Private providers require explicit approved wheels; same-version mismatched
installed archives are refused rather than silently retained.

## Failure attribution and corrections

The first complete post-migration matrices at `3cdacfc3` recorded 7,502 passed,
96 skipped and 21 failed on Python 3.10, and 7,501 passed, 104 skipped and
14 failed on Python 3.13. They are retained as
`final-full-cpu-collection-fixed-310` and `final-full-cpu-collection-fixed-313`.
Earlier collection failures from duplicate test module names were fixed with
package initializers; no test assertions were removed.

- A supported copied OpenPI service folder could not find Apollo's parent-local
  bootstrap. It now imports installed Core CLI directly and invokes the narrow
  installed-only bootstrap only for an original direct `-S` launch. Actual copied
  service-origin/GPU-preflight and direct `-I -S` help cases cover both layouts.
- Thirteen Python 3.10 P10 failures lacked the actual TextGrad provider. The full
  `dev` and `test` extras now declare TextGrad 0.1.8; the real loop was rerun,
  rather than replaced with a stub or skipped.
- Real OpenAI SDK 2.54 tokenization exposed a Core result-type defect not seen by
  the earlier SDK 3.44 profile. Core `5017f632` uses the supported object result
  type followed by strict dictionary/field validation. Both SDK versions passed
  actual HTTP tests on Python 3.10/3.13, and Apollo repeated its actual contracts.
- Architecture guards now admit only 61 reviewed Hebe forwarding files and 62
  exact canonical targets, checked against finite AST templates. Added imports
  or executable policy are rejected. Common/Reasoning/Workflow/native-runtime
  imports remain forbidden; no blanket Learning exemption was introduced.
- Core facade/star-import tests assert exact canonical object identity. The
  PerturbHD CLI test patches the public canonical Diana operation; its argument
  rejection and provenance assertions remain unchanged.
- The VLABench native-client test explicitly requires `openpi_client.image_tools`.
  Its actual pinned client passed on Python 3.10. That client requires NumPy below
  2, so Python 3.13 does not claim this unsupported optional native-client profile.
  All behavioral assertions remain in the case.

## Unaccepted platform and quality scope

Explicit skips identify unselected or unavailable scientific assets/pinned Bio
images, LIBERO/LIBERO-Pro/CALVIN runtimes, rootless Podman/Harbor workflows,
optional RDKit/Regina/openpyxl/Mem0, credentialed external agents, native Linux
process/port behavior and designated live robotics/evaluator profiles. Python
3.10's tomllib-only metadata checks are covered by Python 3.13. Core's separate
actual Mem0/Docker witnesses do not relabel these consumer skips as passes.

Mac CPU acceptance does not establish CUDA/NCCL/distributed updates, native
Megatron execution, JAX OpenPI GPU inference, simulator results, licensed
scientific assets or research effectiveness. Diana's 12 real AIME attempts and
the local improvement run's zero-score tie are recorded quality-negative
observations. Cooperative deadlines cannot interrupt an already blocked file
operation or prove that a remote server stopped computing. These limitations
remain explicit after ownership migration and main integration.
