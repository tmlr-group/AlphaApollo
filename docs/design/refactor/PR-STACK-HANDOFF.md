# Architecture vNext local PR stack handoff

> Status: local-only review candidates. Nothing in this document claims that
> the branches were pushed, approved, frozen, or merged.

This handoff turns the Architecture and Group 1 remediation into four bounded,
strictly ordered pull requests. Each child branch has its parent as a real Git
ancestor, so a PR shows only that layer's capability rather than replaying
Architecture fixes.

## Stack and merge order

```text
main
└── fix/architecture-review-blockers
    └── ready/reasoning-basic-verifier
        └── ready/reasoning-verifier-aggregation
            └── ready/reasoning-single-branch-loop
```

Do not merge a child before its parent. Before any remote write, Jinbo reviews
the local refs and explicitly authorizes the push/PR update.

## PR 1 — Architecture review remediation

Suggested title:

```text
fix(architecture): close PR 134 contract and durability findings
```

Base/head:

```text
base: refactor/architecture-vnext
head: fix/architecture-review-blockers
```

Purpose:

- close source-code findings raised on PR #134;
- keep Schema/Common policy-free and backend-neutral;
- provide minimum Solver/Verifier/Execution protocols;
- make capture, artifact and trajectory persistence fail loudly and auditable;
- document, but not impersonate, external owner/admin approvals.

Important changes:

- GT-bearing success criteria removed from `ProblemView`;
- `is_solve=True` requires PASS and omitted FP risk defaults to `1.0`;
- exact JSON validation, finite numeric validation and strict rollout mapping;
- ArtifactRef occurrence metadata and corruption detection;
- hash-bound capture snapshots with durable input/output failure references;
- crash-tail recovery, one-writer locking and owner-only storage permissions;
- ArtifactStore directories/blobs use `0700`/`0600`;
- Common no longer exports a v2 rollout field profile;
- Learning owns DataProto required-field profiles;
- import gates cover alias, relative and literal dynamic imports;
- pinned `third_party/verl` boundary restored;
- exact migration provenance and old→new Schema disposition documented.

Local verification:

```text
114 passed, 2 skipped
ruff check: pass
ruff format --check: pass
schema snapshot check: pass
compileall: pass
sdist/wheel build: pass
```

Reviewer focus:

- Chentao: integration-branch/main-cutover sequence and canonical sync seam;
- Weikai/Execution owners: ToolRequest/ToolResponse/ToolExecutor boundary;
- Learning owner: capture/DataProto profile and real consumer evidence;
- repository admin: required-check configuration.

This PR does **not** by itself close formal freeze gates.

## PR 2 — Basic verifier seam

Suggested title:

```text
feat(reasoning): add schema-backed single-agent verifier seam
```

Base/head:

```text
base: fix/architecture-review-blockers
head: ready/reasoning-basic-verifier
```

Expected diff:

```text
alphaapollo/reasoning/__init__.py
alphaapollo/reasoning/verifier.py
tests/reasoning/test_verifier.py
```

Scope:

- canonical `reasoning.protocols.Verifier` only;
- `SingleAgentVerifier` through `GenerationBackend` injection;
- exactly one verdict tag and one feedback tag;
- GT-free `ProblemView` prompt;
- PASS/FAIL/INCONCLUSIVE parsing and cost accounting;
- weak opinions remain non-certifying;
- canonical repair feedback lives in `failures[].message`.

Out of scope:

- majority aggregation;
- deterministic certification;
- tool caching;
- propose/evaluate/revise loop.

Local verification:

```text
117 passed, 2 skipped
ruff/schema/format checks: pass
```

This is the recommended bounded replacement shape for remote PR #125.

## PR 3 — Evidence-gated verifier aggregation

Suggested title:

```text
feat(reasoning): add evidence-gated verifier aggregation
```

Base/head:

```text
base: ready/reasoning-basic-verifier
head: ready/reasoning-verifier-aggregation
```

Expected diff remains within:

```text
alphaapollo/reasoning/__init__.py
alphaapollo/reasoning/verifier.py
tests/reasoning/test_verifier.py
```

Scope:

- irreversible-majority early stopping;
- per-call context without verifier instance mutation;
- trust/witness/risk bound to outcomes supporting the winning verdict;
- explicit zero-risk witnessed evidence required for certification;
- conservative handling of missing risk;
- cost counted once;
- cache disabled when allowlist is empty or workspace snapshot is absent;
- cache keys accept only exact JSON and cached values are isolated by deep copy;
- strict mapping coercion for pass/trust/risk/witness/cost;
- implementation details cannot overwrite canonical audit facts.

Local verification:

```text
135 passed, 2 skipped
ruff/schema/format checks: pass
```

## PR 4 — Single-branch auditable loop

Suggested title:

```text
feat(reasoning): add auditable single-branch propose-evaluate-revise loop
```

Base/head:

```text
base: ready/reasoning-verifier-aggregation
head: ready/reasoning-single-branch-loop
```

Expected diff:

```text
alphaapollo/reasoning/__init__.py
alphaapollo/reasoning/loop.py
tests/reasoning/test_single_branch_loop.py
```

Scope:

- Branch=1, `max_rounds` only;
- propose → evaluate → repair feedback → revise;
- certified PASS → `SolutionPackage`;
- candidate/report artifacts and ordered trajectory events;
- certifying witness must resolve from the same ArtifactStore and pass hash check;
- package and terminal event directly reference certifying evidence;
- clean round exhaustion carries a terminal marker distinct from a crash tail;
- canary evidence proves GT is absent from solver/verifier trajectory/artifacts.

Explicitly deferred:

- fork/prune;
- scheduler/global budget;
- checkpoint/rollback;
- UI;
- live model quality evaluation.

Local verification:

```text
139 passed, 2 skipped
ruff check: pass
ruff format --check: pass
schema snapshot check: pass
compileall: pass
sdist/wheel build: pass
```

## Real pinned-verl CPU consumer evidence

Date: 2026-07-21

Environment and source:

```text
host: A800 (CPU-only validation; CUDA was not initialized)
python: 3.12.12
torch: 2.11.0+cu126
verl commit: 74cebc50d424d91a0de967291cf070907c05a47b
DataProto class: actual verl.protocol.DataProto
server log: /home/jinbohu/runs/logs/alphaapollo_dataproto_roundtrip_20260721.log
```

Tested path:

```text
actual DataProto input B=2
→ InferenceRecorder.run_rollout_and_capture
→ actual DataProto output B=4 with n=2
→ output_to_input [0, 0, 1, 1]
→ ArtifactStore manifests/arrays
→ Learning-owned DataProtoAdapter.restore
→ actual DataProto B=4
```

Verified:

- core tensors: prompts, responses, input_ids, attention_mask, position_ids;
- optional `rollout_log_probs` absent without failure;
- non-tensor `sample_id` round-trip;
- `meta_info` round-trip;
- input/output batch sizes and row mapping;
- no vLLM/SGLang/Ray worker process and no CUDA initialization.

Output:

```text
REAL_DATAPROTO_ROUNDTRIP=PASS
INPUT_BATCH=2 OUTPUT_BATCH=4 N=2 MAPPING=[0,0,1,1]
CUDA_INITIALIZED=False
```

This closes the pinned-verl/DataProto CPU consumer check. It does **not** replace
the remaining Learning-owner live vLLM/SGLang multi-turn `n>1` validation for
token semantics, dtype, masking and real backend row order.

## Required human/administrative gates

The stack must not be described as formally frozen until all applicable boxes
are closed:

- [ ] Jinbo authorizes remote push/PR changes.
- [ ] Weikai reviews Common/registry/tool↔sandbox boundaries.
- [ ] Chentao signs M0 decisions and main-cutover sequence.
- [ ] Learning owner reviews profile semantics and live backend evidence.
- [ ] Tool/Sandbox owners accept the execution seam.
- [ ] Evolving owner accepts environment/memory placement.
- [ ] Repository admin enables required checks.
- [ ] Deployment/security owner records retention and encryption policy.
- [ ] PR #125 is actually split/rebased and receives human approval.

## Commands to re-run before an authorized push

Run on each branch:

```bash
python -m pytest -q
ruff check alphaapollo tests
ruff format --check alphaapollo tests
python -m alphaapollo.schema.export
python -m compileall -q alphaapollo
```

On PR 1 and PR 4 also run:

```bash
python -m build
```

Check ancestry:

```bash
git merge-base --is-ancestor \
  fix/architecture-review-blockers ready/reasoning-basic-verifier
git merge-base --is-ancestor \
  ready/reasoning-basic-verifier ready/reasoning-verifier-aggregation
git merge-base --is-ancestor \
  ready/reasoning-verifier-aggregation ready/reasoning-single-branch-loop
```
