# Architecture review disposition

> Review target: PR #134 / Issue #100
>
> Local remediation branch: `fix/architecture-review-blockers`
>
> This file distinguishes implemented fixes from decisions that require named
> owner/reviewer approval. A proposed decision is not described as frozen.

## Status vocabulary

- **FIXED** — implementation and regression test exist on the remediation branch.
- **PROPOSED** — a concrete default is documented/implemented for review, but owner sign-off is pending.
- **OWNER PR** — intentionally belongs to a bounded owner capability PR.
- **ADMIN** — requires repository/deployment administration rather than source code.
- **DEFERRED** — outside Branch=1, with a named gate before it may be used.

## PR #134 findings

| ID | Status | Disposition / evidence | Remaining approval or gate |
|---|---|---|---|
| A-01 boundary decisions | **PROPOSED** | sync `Solver`/`Verifier` seam, structured feedback channel, no universal registry, policy-free Common rule documented | Weikai review; Chentao sign-off; affected Tool/Sandbox/Learning/Evolving owners co-sign their rows |
| A-02 minimum protocols missing | **FIXED** | `reasoning/protocols.py`, `common/execution/protocols.py`, structural contract tests | concrete implementations stay in owner PRs |
| A-03 Common captured Learning policy | **FIXED / PROPOSED** | Schema/Common no longer exports a v2 rollout field profile; `DataProtoAdapter` owns required fields and keeps `rollout_log_probs` optional in its core profile | Xiao/Learning owner co-sign and real consumer test |
| A-04 Schema replacement called refactor | **FIXED** | `MERGE-GUIDE.md` now contains Phase 03–05 disposition matrix and states this is reduction/replacement | owners provide adapters for any retired symbol still consumed |
| A-05 import gate bypass | **FIXED** | parser covers absolute, alias, relative and literal dynamic imports; CI covers `main` and integration base | branch protection is I-06 |
| A-06 provenance not reproducible | **FIXED** | repository URLs, full commits and exact source paths are pinned | each owner PR must repeat its exact source files |
| A-07 verl boundary contradiction | **FIXED** | `.gitmodules` and pinned `third_party/verl@74cebc5...` restored | future changes require separate owner-approved dependency PR |
| A-08.1 contradictory solve | **FIXED** | `is_solve=True` requires `verdict=PASS`; omitted verifier FP risk defaults conservatively to `1.0`; vote counts must fully partition `n` | none |
| A-08.2 GT-bearing ProblemView | **FIXED** | `ProblemView.success_criteria` removed; Solver/Verifier consume only `ProblemView`; Workflow projects from `ProblemSpec` | owner implementations must not create private GT channels |
| A-08.3 JSON truth mutation | **FIXED** | persistent `Any` fields recursively accept only exact JSON values; NaN/Inf, tuples, sets, objects and non-string keys fail before persistence | every additive persistent `Any`/float field must reuse the same validator |
| A-08.4 crash-tail recovery | **FIXED** | complete unterminated JSON is newline-terminated; incomplete JSON alone is truncated; complete unsupported records fail loudly | none |
| A-08.5 artifact occurrence metadata | **FIXED** | `ArtifactRef` carries type/creator/provenance/contamination; clean query checks referenced artifacts | affected consumers review additive snapshot fields |
| A-08.6 corrupt artifact false success | **FIXED** | repeated `put` re-hashes existing content and fails on mismatch | none |
| A-08.7 inference identity/mapping | **FIXED** | strict integer mapping, range revalidation, distinct input/output/final IDs, deeply isolated hash-bound record/ref snapshots, all post-input failure references, object-tensor rejection, normalized secret keys | real `n>1` rollout order remains I-04 |

## Owner-migration findings

| ID | Status | Disposition / evidence | Gate before use |
|---|---|---|---|
| I-01 trajectory concurrency | **FIXED** | in-process mutex serializes append; inherited post-fork writer fails loudly | async writer actor remains optional scaling work |
| I-02 privacy/retention/encryption | **FIXED / PROPOSED** | new/reopened JSONL and artifact blobs are forced to `0600`; artifact directories use `0700`; deployment operator must record encryption/retention before real sensitive data | deployment/security owner approval |
| I-03 multiple readers/ref/query semantics | **DEFERRED** | first thin slice uses one synchronous store; strict `training_eligibility is True` fixed | define read-only reader and cross-run namespace before concurrent/multi-process readers |
| I-04 Learning capture validation | **PARTIAL / OWNER PR** | unit tests plus an actual pinned `verl.protocol.DataProto` CPU B=2→B×n=4 round-trip pass with `[0,0,1,1]` mapping; see `PR-STACK-HANDOFF.md` | Learning owner runs real vLLM/SGLang multi-turn `n>1` and signs token semantics/dtype/shape/masking/backend row order |
| I-05 tools/sandbox/workspace implementation | **OWNER PR** | Group 0 supplies runtime Protocol only | #102/#108 owners define lifecycle, isolation, registry and security implementation |
| I-06 required checks/protection | **ADMIN** | workflow filters cover `main` and `refactor/architecture-vnext`; source checks pass | repo admin configures Python 3.10/3.13, wheel, schema and boundary checks as required |
| I-07 Generation defaults | **FIXED** | retry/timeout documented as overrideable transport defaults; sampling is mandatory owner input; public provider-client bypass removed | first real consumer confirms provider options |
| I-08 thin slice | **FIXED locally, review pending** | `ready/reasoning-single-branch-loop` contains CPU propose→fail→revise→certified PASS→SolutionPackage with ordered GT-free trajectory/artifacts | Jinbo/Shiyang/Chentao review; optional live model evidence after CPU merge |

## PR #125 / Group 1 findings

| Finding | Status | Disposition |
|---|---|---|
| Basic verifier mixed with aggregation | **FIXED locally** | `ready/reasoning-basic-verifier` retains the bounded SingleAgent seam; aggregation and loop are two successive branches |
| ambiguous output prompt | **FIXED** | prompt requires exactly one selected verdict tag and one feedback tag |
| duplicate Verifier contract | **FIXED** | implementation imports canonical `reasoning.protocols.Verifier` |
| GT visible on submission object | **FIXED** | shared `ProblemView` contains no success criteria |
| feedback has multiple interpretations | **FIXED** | revise reads only deduplicated `failures[].message` through `repair_feedback` |
| early stop can choose wrong winner | **FIXED** | early stop waits for an irreversible configured majority |
| per-call context mutates verifier | **FIXED** | override is local to one `verify` call |
| losing evidence can certify winning PASS | **FIXED** | trust/witness/risk are selected only from outcomes supporting the winning verdict |
| unspecified FP risk certifies | **FIXED** | certification requires witnessed PASS evidence with explicit `false_positive_risk == 0.0` |
| verifier calls double counted | **FIXED** | outcome costs are summed once and minimum executed-call count is enforced |
| empty cache allowlist enables defaults | **FIXED** | empty `frozenset()` now disables all caching |
| stateful tool result cached without snapshot | **FIXED** | missing snapshot disables caching; keys reject non-exact JSON; cached values are deep-copy isolated |
| permissive mapping coercion changes truth | **FIXED** | `passed`, trust, risk, witness and cost mappings use strict validated types |
| custom details overwrite audit facts | **FIXED** | canonical feedback/risk/witness fields win over implementation details |
| witness ref exists but bytes are missing/corrupt | **FIXED** | thin-slice composition resolves and hashes certifying witnesses before packaging |
| clean max-round termination resembles a crash | **FIXED** | final non-solve verifier event carries `terminal=true` and `termination_reason=max_rounds` |

## Formal freeze checklist

Source-code remediation is not equivalent to formal freeze. The following
external actions remain mandatory:

- [ ] Weikai reviews Common/registry/tool↔sandbox boundaries.
- [ ] Chentao signs M0 decisions and canonical sync seam.
- [ ] Learning owner co-signs capture/DataProto profile and supplies real consumer evidence.
- [ ] Tool/Sandbox owners co-sign ExecutionContext/ToolRequest/ToolResponse seam.
- [ ] Evolving owner co-signs environment/memory placement.
- [ ] Repository administrator enables required branch checks.
- [ ] PR #125 is split/rebased and receives human approval.
- [ ] Thin-slice trajectory evidence is reviewed before broad migration is announced.
