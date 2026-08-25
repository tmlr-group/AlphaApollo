# Architecture review disposition

> Review target: PR #134 / Issue #100
>
> Local remediation branch: `fix/architecture-review-blockers`
>
> This file distinguishes implemented fixes from decisions that require named
> owner/reviewer approval. A proposed decision is not described as frozen.
>
> Scope: Group 0 / PR #134 only. Group 1 implementation and PR #125 are owned
> and reviewed separately.

## Status vocabulary

- **FIXED** — implementation and regression test exist on the remediation branch.
- **PROPOSED** — a concrete default is documented/implemented for review, but owner sign-off is pending.
- **OWNER PR** — intentionally belongs to a bounded owner capability PR.
- **ADMIN** — requires repository/deployment administration rather than source code.
- **DEFERRED** — outside Branch=1, with a named gate before it may be used.

## PR #134 findings

| ID | Status | Disposition / evidence | Remaining approval or gate |
|---|---|---|---|
| A-01 boundary decisions | **PROPOSED** | sync `Solver`/`Verifier` seam, structured feedback channel, no universal registry, policy-free Common rule documented | Weikai review; affected Tool/Sandbox/Learning/Evolving owners co-sign their rows |
| A-02 minimum protocols missing | **FIXED** | `reasoning/protocols.py`, `common/execution/protocols.py`, structural contract tests | concrete implementations stay in owner PRs |
| A-03 Common captured Learning policy | **FIXED / OWNER CO-SIGNED** | the Learning adapter schema no longer exports a v2 rollout field profile; `DataProtoAdapter` owns required fields; Xiangyu accepted the five-field core, sampling-time optional `rollout_log_probs`, input/output token semantics, and Learning-owned padding mask | real vLLM/SGLang consumer evidence remains I-04 before the profile is called final |
| A-04 global Schema replacement called refactor | **FIXED** | `MERGE-GUIDE.md` contains the Phase 03–05 disposition matrix; retained records now live with their component owners and unused global records are explicitly retired | owners provide adapters for any retired symbol that gains a proven consumer |
| A-05 import gate bypass | **FIXED** | parser covers absolute, alias, relative and literal dynamic imports; CI covers `main` and integration base | branch protection is I-06 |
| A-06 provenance not reproducible | **FIXED** | repository URLs, full commits and exact source paths are pinned | each owner PR must repeat its exact source files |
| A-07 verl boundary contradiction | **FIXED** | `.gitmodules` and pinned `third_party/verl@74cebc5...` restored | future changes require separate owner-approved dependency PR |
| A-08.1 contradictory solve | **FIXED** | `is_solve=True` requires `verdict=PASS`; omitted verifier FP risk defaults conservatively to `1.0`; vote counts must fully partition `n` | none |
| A-08.2 GT-bearing ProblemView | **SUPERSEDED** | the unused global `ProblemView`/`ProblemSpec` models were retired; current `WorkflowInput`, `AgentTask`, and `VerificationRequest` carry the ground-truth-free runtime data | owner implementations must not create private GT channels |
| A-08.3 JSON truth mutation | **FIXED** | persistent `Any` fields recursively accept only exact JSON values; NaN/Inf, tuples, sets, objects and non-string keys fail before persistence | every additive persistent `Any`/float field must reuse the same validator |
| A-08.4 crash-tail recovery | **FIXED** | complete unterminated JSON is newline-terminated; incomplete JSON alone is truncated; complete unsupported records fail loudly | none |
| A-08.5 artifact occurrence metadata | **FIXED** | `ArtifactRef` carries type/creator/provenance/contamination; clean query checks referenced artifacts | affected consumers review additive snapshot fields |
| A-08.6 corrupt artifact false success | **FIXED** | repeated `put` re-hashes existing content and fails on mismatch | none |
| A-08.7 inference identity/mapping | **FIXED** | strict integer mapping, range revalidation, distinct input/output/final IDs, deeply isolated hash-bound record/ref snapshots, all post-input failure references, object-tensor rejection, per-key secret redaction, opt-in namespaced mapping injection with collision rejection | real `n>1` rollout order remains I-04 |

## Owner-migration findings

| ID | Status | Disposition / evidence | Gate before use |
|---|---|---|---|
| I-01 trajectory concurrency | **FIXED** | in-process mutex serializes append; inherited post-fork writer fails loudly | async writer actor remains optional scaling work |
| I-02 privacy/retention/encryption | **FIXED / PROPOSED** | new/reopened JSONL and artifact blobs are forced to `0600`; artifact directories use `0700`; deployment operator must record encryption/retention before real sensitive data | deployment/security owner approval |
| I-03 multiple readers/ref/query semantics | **DEFERRED** | first thin slice uses one synchronous store; strict `training_eligibility is True` fixed | define read-only reader and cross-run namespace before concurrent/multi-process readers |
| I-04 Learning capture validation | **PARTIAL / OWNER PR** | unit tests and standing CPU-torch CI run `tests/learning/test_real_verl_dataproto.py` against the pinned submodule, covering a genuine `verl.protocol.DataProto` CPU B=2→B×n=4 round-trip with `[0,0,1,1]` mapping; field semantics co-signed by Xiangyu | Learning owner runs real vLLM/SGLang multi-turn `n>1` and signs dtype/shape/masking/backend row order before declaring that profile final |
| I-05 tools/sandbox/workspace implementation | **OWNER PR** | Group 0 supplies runtime Protocol only | #102/#108 owners define lifecycle, isolation, registry and security implementation |
| I-06 required checks/protection | **ADMIN** | workflow filters cover `main` and `refactor/architecture-vnext`; source checks pass | repo admin configures Python 3.10/3.13, wheel, schema and boundary checks as required |
| I-07 Generation defaults | **FIXED** | retry/timeout documented as overrideable transport defaults; sampling is mandatory owner input; public provider-client bypass removed | first real consumer confirms provider options |
| I-08 Reasoning thin slice | **OWNER PR / NOT A #134 GATE** | Group 1 owns the propose→evaluate→revise implementation and evidence | review in the Group 1 branch/PR; do not mix its implementation into Group 0 |

## Accepted cutover decision (2026-07-21)

Chentao recorded that the proposed Schema is acceptable as an initial baseline
and may be refined when concrete requirements emerge. He also confirmed that no
downstream consumer currently depends on `main`, so `main` need not remain
continuously runnable during this stage. Therefore PR #134 is a coordinated
clean-foundation cutover, not an integration branch that must wait for the
Group 1 thin slice. It may merge after the PR #134 reviewer comments are
addressed and the updated commit receives review.

This decision resolves the earlier cutover-order objection. It does not turn
the initial Schema into a final frozen training profile: live backend semantics
remain owned by Learning and should be refined additively through review.

## Formal freeze checklist

Source-code remediation is not equivalent to formal freeze. The following
external actions remain mandatory:

- [ ] Weikai reviews Common/registry/tool↔sandbox boundaries.
- [x] Chentao accepts the initial Schema baseline and clean-foundation cutover.
- [x] Learning owner co-signs capture/DataProto field semantics.
- [ ] Learning owner supplies real vLLM/SGLang consumer evidence before final profile freeze.
- [ ] Tool/Sandbox owners co-sign ExecutionContext/ToolRequest/ToolResponse seam.
- [ ] Evolving owner co-signs environment/memory placement.
- [ ] Repository administrator enables required branch checks.
- [ ] PR #134 receives review on the updated remediation commit.
