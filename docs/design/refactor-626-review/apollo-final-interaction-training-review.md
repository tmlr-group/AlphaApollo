# Apollo final review: interaction and training compatibility

This is a preserved detailed review snapshot. Its original ranges and findings
remain intact; the [consolidated review](final-skill-review.md) and [V3 evidence](README.md)
record subsequent validation and current delivery status. Raw evidence names refer
to the retained task archive, not files bundled beside this document.

Review date: 2026-11-04. Reviewer scope is the full relevant delta from
`a7697092b32cbdef519597c76f1edda128c7b99e` to initial candidate
`f0b696cb47b77bed1bf1e69c3481989e0cbeeecd`, followed by the corrections below.
This is a substantive source review, not an inference from previously green
test counts. The governing review workflow and checklist were read from Core
`5a7bf834463a7199ec4219a0bcae116c4c1101a6`, together with Apollo's repository
instructions. The user's scoped reviewer waiver is handled by the delivery
owner; this file neither changes repository policy nor publishes a branch.

## Current disposition

**Substantive findings are corrected and independently re-reviewed; the final
Hebe full-suite pair and installed V3 consumer validation have passed.** Apollo's
legacy export defects have been corrected and re-reviewed. No additional
actionable defect was found in the examined workbench/interaction relocation.
GPU/distributed execution is not certified by this CPU review.

## Validated findings and corrections

1. **P2: legacy architecture wildcard exports and package child routing.**
   `learning/off_policy/pretrain/archs/__init__.py` exposed `ARCH_REGISTRY` as an
   attribute but excluded it from `__all__`. Package-level `from ... import
   archs/main_pretrain/causal_mlp` could return canonical children after they had
   already been imported, bypassing the intended legacy child module. The
   `causal_mlp` leaf also lacked wildcard exports for its four lazily moved model
   classes. Actual import probes reproduced both import-order and wildcard
   failures. Apollo commit `d4317cdd1fc0d17faec172adc03517dfb5b38ef5` fixes only
   the legacy facade routing/export lists and corresponding finite AST guards
   and regressions; it copies the provider's export list before extending it.
   Canonical implementations remain unchanged. Re-review found no broadened
   learning dependency exemption.

2. **P1: direct legacy DPO calls silently changed objective configuration.**
   Apollo's exact-module alias forwards `run_dpo` and `build_dpo_trainer` to
   Hebe. Those public functions read only `alphahebe.dpo`, while normalization
   was limited to the off-policy dispatcher. A real invocation of the trainer's
   loss construction with only model allocation doubled showed requested
   `beta=0.7`, `label_smoothing=0.2`, `reference_free=true` become
   `0.1`, `0.0`, `false`; cached-reference requirements remained enabled.
   Hebe commit `4bb560cc07e318f790034c8418fee1a348d71ca7` invokes the existing
   normalizer at both public boundaries before validation/native imports.
   The exact module aliases and function signatures remain unchanged. Actual
   native fit/loss CPU tests cover both public entries and both namespaces,
   nondefault objective values, reference-free data, caller preservation,
   invalid values and conflicting namespaces.

3. **P1 follow-up: relative interpolation in the existing namespace normalizer.**
   The independent adjacent-API reviewer reproduced a legacy DPO value
   `${..desired_beta}` changing scope when its subtree moves from `alphaapollo`
   to `alphahebe`. With sibling values 0.7 and 0.1 respectively this silently
   becomes 0.1; without the canonical sibling it raises an interpolation error.
   This is not waived by the direct-entry fix or prior full-suite results.
   Hebe commit `9a4b6e47f616461f4d5f6ff048a8dbc2333ddcac` preserves the original
   node location and exposes a missing canonical key with a lazy absolute alias.
   Repeated normalization preserves that owner instead of creating a reverse
   alias cycle. Existing explicit canonical keys retain the previous conflict
   and ownership rules. Both original reproductions independently pass after
   repair; a three-pass test covers nested resolver references, conflicting
   sibling values, later dependency changes, canonical writes and unchanged
   caller state. Actual native fit/loss tests exercise dispatcher, run and
   constructor entries with those relative references.

The earlier V2 Hebe runtime `e727c2f1` and delivered `f9bcc6e1` post-main checks
remain historical narrow evidence. They did not exercise direct legacy DPO
configuration and do not establish that this newly discovered defect was absent.

## Examined source and callers

- All changed `alphaapollo/learning` compatibility modules, their canonical
  Hebe targets, package initializers and launcher bodies. This includes native
  rollout contracts/adapters, collectors, retry/group filtering, provenance,
  reward managers, task runners/trainers, HF actor/rollout registration, DPO,
  SFT dispatch, Megatron registries/architectures/datasets/forward/tokenizers,
  checkpoint converters and parity/mapping entry points. Reviewed the actual
  package/leaf import shapes, custom Hydra path behavior, namespace validation,
  native `alphaapollo` configuration keys and lazy optional dependencies.
- `alphaapollo/native_runtime.py`, `common/runtime_events.py`, the Reasoning
  observation alias and actual producer/consumer functions. The public port
  keeps exact generation/runtime class identities; timing event payloads keep
  task objects and stage values while removing an eager Reasoning dependency.
- All changed `alphaapollo/workbench` product hunks: `__main__.py`, `api.py`,
  `http.py`, `migrate.py`, `recovery.py`, `storage.py`, and relocated assets.
  Read complete API route/projection/mutation functions, old HTTP handlers and
  canonical Core GUI transport, service/setup transition callers, checkpoint
  binding/read/validation, safe file reads and atomic writes. Authentication
  and framing remain transport-owned; approvals, cancellation, continuation,
  conversation ownership and projections remain Apollo-owned. The added Core
  and GUI content identities intentionally tighten recovery binding.
- Complete changed approval/deadline functions in
  `common/execution/sandbox/approved_python.py` and
  `common/execution/tools/approved_python.py`, plus RunControl deadline
  propagation and callers. Preflight/container creation consumes remaining
  time; owned cleanup and approval checks were not replaced with a generic
  training path.
- Changed workbench API/HTTP/conversation/recovery/interaction/Python-lifecycle
  tests, learning tests, finite import guards, frontend forwarding scripts and
  the canonical GUI launcher/transport. Existing frontend product JavaScript,
  HTML/CSS and image assets were compared byte-for-byte with the base.

The provider-neutral Hebe control/search/method implementation review belongs
to the other explicitly assigned provider slice. This report does not claim
that training parity is a substitute for that separate review. Installation,
CI, remote protections and final artifact publication are likewise separate
delivery-owner checks.

## Comparison evidence

`compare_apollo_training_bodies.py` maps 51 legacy modules to canonical owners.
It found 149 declaration bodies equal after explicitly removing imports and
docstrings and normalizing the documented owner/class names; 17 changed bodies
and seven moved declarations were then examined. This is a semantic comparison
aid, not a raw-byte equivalence claim. The inventory and full differing bodies
are in `training-body-parity.json` and `training-body-deltas.txt` in the retained `.refactor/review` archive. The seven moved causal-MLP classes/HF helpers were also compared against
their actual destination in `training-moved-body-parity.json`; all seven bodies
match after excluding imports/docstrings.

The non-mechanical algorithm-adjacent changes reviewed include finite DPO
validation, declared conversion precision, DCP scalar/dtype handling,
`mask_id=0` preservation, the explicit unsupported HF-load bridge failure,
packaged parity-model lookup, and the generic HF result-to-verl conversion.
The direct-DPO configuration finding arose from examining these differences,
despite passing previous CLI-oriented tests.

All six base `alphaapollo/workbench/web` assets match their Core GUI `678b8894`
counterparts byte-for-byte. The live browser journey implementation,
Playwright config and lockfile also match; frontend package/check/test changes
are source ownership/path changes. The legacy live script forwards to an
explicit Core GUI source path and preserves arguments/status. This comparison
does not claim `.gitignore` files are identical or that browser mocks are real
provider acceptance. Separate V2 real-model control/conversation evidence is
retained under `evidence/hebe-gui/real-control-conversations-708854d7`.

## Commands and executed checks

Commands used `git diff BASE HEAD -- <scoped paths>`, `git show BASE:<path>`,
complete source reads, `rg` caller/export searches and the retained comparison
scripts. Targeted/runtime checks used the shared runner and read-only existing
dependency environments; no installed V2 package was replaced.

| Evidence directory under `.refactor/evidence` | Actual result |
| --- | --- |
| `review/20261104T010012538542Z-apollo-legacy-exports` | Reproduced missing wildcard `ARCH_REGISTRY` |
| `review/20261104T010330192026Z-apollo-legacy-child-exports` | Reproduced canonical-first child routing and missing lazy wildcard classes |
| `review/20261104T010552222222Z-apollo-legacy-export-family-regression` | 53 targeted compatibility/import-boundary tests passed |
| `review/20261104T010729993287Z-apollo-d431-learning-full` | Clean `d4317cdd`: complete `tests/learning`, 262 passed, one absent `megatron.bridge` skip, 16.66s pytest/17.633s wrapper; actual source origin printed |
| `review/20261104T010911628734Z-apollo-direct-dpo-config` | Reproduced wrong actual loss constructor arguments and reference policy |
| `hebe/20261104T011418196217Z-review-direct-dpo-public-boundaries` | 52 focused CPU tests passed, 5.34s; source diff later committed unchanged as `4bb560c` |
| `review/20261104T011801558192Z-adjacent-learning-relative-config` | Adjacent reviewer reproduced moved-relative-reference resolution error |
| `review/20261104T011848692304Z-adjacent-learning-relative-silent-value` | Adjacent reviewer reproduced silent 0.7 to 0.1 objective change |
| `hebe/20261104T012547124080Z-review-relative-dpo-public-boundaries` | 55 focused CPU tests passed, 6.67s; semantics committed as `9a4b6e47` after formatting |
| `review/20261104T012712551531Z-independent-dpo-normalization-repair` | Independent reviewer: six namespace tests passed on clean `9a4b6e47` |
| `review/20261104T012712541330Z-independent-dpo-original-repros-repaired` | Independent original missing/shadow sibling reproductions pass through three normalizations and subsequent writes |
| `hebe/20261104T011711012542Z-review-4bb560c-py310-full` | Preserved mixed-profile failure: 3,031 passed, 36 failed, 78 skipped, 367.07s; parent new source versus original editable Hebe in child interpreter |
| `hebe/20261104T012933777148Z-diagnose-mixed-source-worker-identity` | Bounded two-case diagnosis reproduced exact implementation mismatch; retained private logs reject changed implementation before model calls |
| `hebe/20261104T013056904192Z-v3-9a4b6e47-source-py310-full` | Clean `9a4b6e47`, current V3 providers and matching editable child: 3,070 passed, 78 explicit skips, 382.43s pytest/384.620s wrapper; source unchanged |
| `hebe/20261104T013958368692Z-v3-9a4b6e47-source-py313-full` | Clean `9a4b6e47`, current V3 providers and matching editable child: 2,972 passed, 94 explicit skips, 374.81s pytest/377.080s wrapper; source unchanged |
| `apollo/20261104T013325102975Z-review-v3-installed-learning-cpu312` | Delivery owner: installed V3 learning/generation 359 passed and one missing Megatron bridge skip; installed public-DPO selection 55 passed without skips |
| `review/20261104T014646153883Z-v3-preference-dataset-legacy-public-identity` | Actual installed Torch profile: exact legacy/canonical preference module identity and all eight base wildcard exports passed; site-packages origin printed |
| `final-six-wheel-audit-v3` and `hebe-protected-v3` | Independent reviewer: both install orders, 51 commands/12 adapter executions; fresh no-Apollo/no-Torch protected/history pair plus six namespace tests, eight passed without skips |

Ruff check/format and `git diff --check` passed for both correction slices.
The earlier 356-case learning acceptance included generation contracts; it is
not relabeled as the 262-case `tests/learning` run. The causal-MLP lazy-export
test uses explicit sentinel exports because Megatron is unavailable; the real
canonical builder identity is checked, but native Megatron classes were not
executed. Native DPO tests retain actual recipe, dataset, fit loop and Torch loss
and gradients; model allocation, distributed state and GPU compute are doubled.

## Final status and limits

- Both clean Hebe complete source suites, the installed V3 provider combination
  and the Apollo learning consumer rerun have passed as recorded above. The correction
  is frozen at `9a4b6e47`; its wheel has 345 Git-exact package files, every Python
  file present, and only the inherited nonruntime Pi `.gitignore` omission.
  Fresh review environments preserve the original dependency versions and leave
  all V2 environments unchanged. Source full suites use a matching editable
  checkout so child `__file__` and private-worker content contracts agree;
  installed V3 checks use the immutable wheel separately.
- CUDA/FSDP/Megatron, multi-GPU synchronization and scientific quality are
  explicit M3 gates. CPU parity and actual local GUI execution do not close them.
- Workbench Stop reports the provider outcome as unknown when transport is
  cancelled; approval fixtures are trusted scoped execution, not a strong OS
  isolation certificate. Shared workspace conversation branches and retained
  browser screenshot limitations remain documented.

This substantive review slice is complete. All validated defects in its scope
are corrected and independently checked. The delivery owner separately records
combined publication, integrated-SHA post-main checks and remaining M3 limits.
