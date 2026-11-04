# Consolidated skill-based final review

Date: 2026-11-04. This record consolidates the substantive Apollo review, the adjacent Hebe corrections, and the independent repair reviews. It records completed code review and bounded checks; it does **not** approve pending final validation, publication, merging, or issue closure.

## Authority, range, and method

The initial full Apollo review range was `a7697092b32cbdef519597c76f1edda128c7b99e..f0b696cb47b77bed1bf1e69c3481989e0cbeeecd`. Reviewers read the exact Core `.agents/skills/3-review-pr/SKILL.md` and `.agents/skills/_shared/review-checklist.md` at `5a7bf834463a7199ec4219a0bcae116c4c1101a6`, plus applicable Apollo policy and validation guidance. The delivery reviewer additionally read the implementation/delivery, PR-writing and post-merge references.

The user explicitly waived an independent **human** reviewer for this task and authorized skill-based review, repairs until checks pass, and ordinary main integration. This is a task-specific authorization, not human approval, a general policy change, a waiver of server protections, or permission for force-push/administrative bypass.

Reviewers examined changed hunks and complete relevant functions/callers against the baseline, canonical destination modules, dependency profiles, and isolated deployment contexts. They used `git diff`, `git show`, `rg`, full-function reads, normalized-body comparison aids, actual import probes, and bounded execution witnesses. Previously green suites were context, not a substitute for review. Repairs were reviewed and checked separately, with original failures retained.

Current integrated Apollo candidate: **`055ceab8594e7f474c895ec1d60296c1f2e925c8`**. The adjacent Hebe repair candidate is **`9a4b6e47f616461f4d5f6ff048a8dbc2333ddcac`**. Git history was inspected to confirm the Apollo integration commits below; the final one pins that exact Hebe revision in the CI provider action.

## Reviewed slices

| Slice | Substantive coverage | Detailed record |
| --- | --- | --- |
| Installation and governance | Installer/private-wheel selection, same-version origin checks, `-I -S` bootstrap, packaging/base isolation, CI provider provisioning, command extras, pinned guidance, and delivery limits | [Installation/governance review](apollo-final-install-governance-review.md) |
| Composition and execution | Public execution/native ports, Workflow callers, optimization/CAS selection and reload, deadline/cancellation contracts, trajectory/usage projections, CLI dispatch, and staged Bio/tool deployment | [Composition review](apollo-final-composition-review.md) |
| Providers and facades | Core mechanism aliases, Diana formal/preparation resources, source-root defaults, robotics/Bio contracts, memory, and unbundled Hebe consumers | [Provider review](apollo-final-provider-review.md) |
| Interaction and training | Workbench API/transport/recovery/storage/approval transitions, byte-identical frontend migration, Learning aliases/exports, native training, HF/DPO/Megatron call shapes and algorithm-adjacent changes | [Interaction/training review](apollo-final-interaction-training-review.md) |
| Independent repair reviews | Robotics manifest/receipt/image trust and host-artifact independence; direct training configuration and lazy interpolation semantics | [Robotics repair review](apollo-robotics-provider-review.md), [Learning entrypoint review](apollo-learning-entrypoint-review.md) |

The training comparison mapped 51 legacy modules, found 149 normalized declaration bodies equal, and examined the 17 changed bodies plus seven moved declarations. Six workbench web assets and the live browser implementation matched their canonical counterparts byte-for-byte. These comparison aids do not claim all implementations are mechanically identical or replace the read-through of changed behavior.

## Six concrete findings and corrections

| Finding | Observed impact | Correction and review disposition |
| --- | --- | --- |
| 1. Legacy Learning exports and child routing | Wildcard imports lost `ARCH_REGISTRY` and lazy causal-model classes; canonical-first imports could bypass legacy child entrypoints | Apollo `d4317cdd`: preserves export lists and routes legacy children explicitly. Reviewed finite import guards remain narrow. |
| 2. SAM3 service-profile dependency | The advertised `robotics-services` extra could not supply the Core CLI imported by its installed entry point | Apollo `d6799264`: declares CLI in the extra and documents approved wheel provisioning. Resolver and actual installed cold-help evidence confirm the repair. |
| 3. Copied STATE image operation | The build/post-build copied-file invocations required CLI/full Apollo although their standalone image context supplied neither | Apollo `5dc84b4a`: four private fixed commands call the existing verified operation via stdlib `runpy`; public CLI remains in Core, all identity/runtime checks retained. |
| 4. Robotics image providers | Generated simulator images mounted Apollo but lacked the newly required Core, CLI and Diana distributions | Apollo `33fae0d5`: validates explicit approved wheels, stages/rechecks them, reinstalls the exact providers, and binds version-2 receipts to immutable image/provider identities. Independent review passed. |
| 5. Direct DPO legacy namespace | `run_dpo` and `build_dpo_trainer` silently used default objective/reference policy for direct `alphaapollo.dpo` configurations | Hebe `4bb560c`: normalizes at both public boundaries before validation/native allocation. Actual CPU fit/loss checks preserve nondefault beta, smoothing and reference-free policy. |
| 6. Relative interpolation scope | Moving raw legacy configuration changed `${..desired_beta}` resolution, causing an exception or silent beta 0.7→0.1 change | Hebe `9a4b6e4`: preserves the original node and provides a lazy canonical alias. Repeated conversion is idempotent; independent original repros now preserve values and writeback. |

The first entry groups the related export/import-order manifestations as one compatibility finding. The relative-reference reports used different priority labels, but all reviewers treated its silent objective change as mandatory to correct before delivery. All six concrete findings have bounded repair evidence; this is not an aggregate final-suite or merge approval.

Exact correction revisions:

- Apollo exports: `d4317cdd1fc0d17faec172adc03517dfb5b38ef5`.
- Apollo SAM3 profile: `d67992643e17100f9c88b1c699a1792f225a3f03`.
- Apollo STATE integration: `5dc84b4a55e3e3a4d760e237fc7479cde2aeed2f`, from independently prepared `b7d8ea3e78af719fa5e4b0e9a1f8779391c29b8d`.
- Apollo robotics integration: `33fae0d544f4d23637f216035e38072cf06e7bb1`, from independently reviewed `e0f174221cc6d31cf1ffc4daa04b34267e106358`.
- Hebe direct-DPO repair: `4bb560cc07e318f790034c8418fee1a348d71ca7`.
- Hebe interpolation repair: `9a4b6e47f616461f4d5f6ff048a8dbc2333ddcac`.
- Apollo exact Hebe pin integration: `055ceab8594e7f474c895ec1d60296c1f2e925c8`.

## Completed evidence and its limits

Evidence paths below are relative to `.refactor/evidence`, unless stated otherwise. Each runner receipt retains the actual command, source revision/dirty state, content fingerprint, exit status and output. Counts are not added together because some selections overlap.

| Check | Observed result and evidence |
| --- | --- |
| Composition contracts | 72 passed in `review/20261104T010257855912Z-apollo-composition-contracts-f0b696cb`; unrelated Learning repair files were present and unchanged, selected composition remained at the reviewed source. |
| Learning facade correction | 53 targeted checks, then complete `tests/learning` at clean `d4317cdd`: 262 passed, one explicit missing-Megatron-bridge skip. `review/20261104T010552222222Z-apollo-legacy-export-family-regression` and `review/20261104T010729993287Z-apollo-d431-learning-full`. |
| SAM3 correction | 15 service/command cases passed. Actual old/new full-extra resolver dry runs show the corrected extra selects CLI; a minimal installed Apollo+CLI environment passes dependency consistency and actual console help without eager model imports. `review/20261104T011146029272Z-sam3-command-profile` and `review/sam3-installed-profile-resolved/report.json`. No SAM3 model/GPU run claimed. |
| STATE correction | 16 copied-context/identity cases passed with real CPU Torch serialization; 27 Bio-profile cases passed with one explicit missing-Torch skip. `review/20261104T010939173306Z-state-image-actual-torch-copied-context` and `review/20261104T010939180949Z-state-image-bio-profile-310`. Official assets/full images were not used. |
| Robotics correction | Final focused source checks: 120 passed on Python 3.13; 119 passed and one pre-existing metadata skip on 3.10. Independent provider checks: 13 passed. Actual small Docker witness restored 988 wheel members after deliberate base corruption, passed dependency checks, imported real verifiers/backends, encoded PNG and ran six CLI helps. See `apollo-robotics-review/20261104T012025147540Z-final-providers-contracts-313`, corresponding `-310` record, `review/20261104T012246140798Z-robotics-provider-independent-contracts`, and `.refactor/review/robotics-provider-image-v3/result.json`. No simulator/GPU qualification claimed. |
| Direct-DPO correction | 52 focused CPU cases passed for the public-entry fix; expanded relative-reference/public-entry selection passed 55. Actual recipe/data/fit/loss/gradient behavior is retained; native GPU allocation/distributed compute is doubled. `hebe/20261104T011418196217Z-review-direct-dpo-public-boundaries` and `hebe/20261104T012547124080Z-review-relative-dpo-public-boundaries`. |
| Independent interpolation repair | Six namespace checks and both original counterexamples passed at clean `9a4b6e4`, including three conversions, lazy dependency updates, canonical writes and caller preservation. `review/20261104T012712551531Z-independent-dpo-normalization-repair` and `review/20261104T012712541330Z-independent-dpo-original-repros-repaired`. |
| Guidance integrity | The root's retained governance check verified 23 pinned guidance file hashes and six required provider ancestry relationships; `.refactor/review/release-governance-report.json`. This is not server-protection or hosted-CI evidence. |

Failed initial witnesses remain recorded: the SAM3 offline resolver lacked ordinary cached dependencies; the first STATE training-environment selection lacked AnnData; the first robotics BuildKit raw-ID attempt failed before provider installation. Successful corrected witnesses are identified separately. These failures are not erased, and harness/environment corrections are not relabeled as product fixes.

## Current candidate checks and remaining gates

The [current V3 evidence record](README.md) incorporates the completed corrected
Apollo and Hebe CPU matrices, 359 installed Learning/Generation passes plus one
explicit skip, 55 installed direct-DPO passes, 51 six-wheel audit commands and
12 adapter executions, and eight protected-profile passes. Its
[evidence index](evidence-index.json) binds exact artifacts and original receipts.
These new checks validate the corrected pair; the old `708854d7`/`e727c2f1`
records remain historical.

All six concrete review findings are corrected and their affected implementations
have been independently re-reviewed. Detailed slice reports intentionally retain
their original timestamps and then-pending statements; this consolidation and the
current evidence record supersede only their current-status summaries.

The user restored GitHub authorization and [draft PR #648](https://github.com/tmlr-group/AlphaApollo/pull/648)
now exists. V3 P10 passed 17 fault/durability cases and the actual cached-model run/resume:
11 initial dispatches, zero on resume, and a zero-score tie retaining the incumbent.
Ordinary corrected-main integration and actual post-main checks remain pending. No human reviewer is pending under the user's
explicit task waiver. No hosted-CI success, merge, publication of these corrected
candidates, or issue closure is claimed here.

M3 limits remain explicit: CUDA/FSDP/Megatron and multi-GPU behavior, official
Bio/robotics assets and simulators, protected production isolation, and scientific
or model-quality acceptance are not established by these local checks. Workbench
cancellation may leave provider completion unknown; transport cancellation is not
proof of remote backend termination. These limitations remain after code review.
