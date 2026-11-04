# Issue 626 delivery record

Date: 2026-11-04, Asia/Hong_Kong. The current corrected runtime is Apollo
`055ceab8594e7f474c895ec1d60296c1f2e925c8` with Hebe
`9a4b6e47f616461f4d5f6ff048a8dbc2333ddcac`. The complete six-artifact identities
and measured results are in the [V3 review record](refactor-626-review/README.md)
and [evidence index](refactor-626-review/evidence-index.json).

All six substantive review findings are repaired and independently re-reviewed.
The user explicitly waived a human reviewer for this task and authorized skill
review, corrections and ordinary integration. This does not change general policy,
server requirements or permission to force-push. No human-review wait remains.

## Actual main and current candidate

| Repository | Last verified remote main | Current delivery scope |
| --- | --- | --- |
| AlphaCore-dev | `bd7cd59e770381d6cf0a1f57648327bfaad4b8dc` | Existing provider runtime and post-main evidence retained; new review-evidence docs not yet published |
| AlphaDiana-dev | `47f4485cbef6ab2b4582393932a3b51ea976f76f` | Existing provider runtime and bounded post-main evidence retained |
| AlphaHebe-dev | `f9bcc6e1815e958c7e07c8b6869233bf13b85c52` | Direct-DPO/interpolation correction `9a4b6e47` passed full matrices; correction integration/post-main pending |
| AlphaApollo-v3-dev | `a7697092b32cbdef519597c76f1edda128c7b99e` | Corrected055 on `refactor/626-continuous`; [draft PR #648](https://github.com/tmlr-group/AlphaApollo/pull/648) exists; main not merged |

The GitHub App now authorizes all four repositories. At the latest recorded
observation, Apollo `055ceab8` has no hosted action/check/status result, so no hosted-CI
pass is claimed. Apollo/Hebe branch APIs reported no protection/required contexts;
the rulesets endpoint returned 403. No setting was changed or bypassed. The other
open draft PR #628 covers separate robotics issue #616 scope and is not included.
External observations and hashes are retained in the evidence index.

## Completed corrected-candidate validation

- Full Apollo source matrices: Python 3.10 **7,546 passed / 95 skipped**;
  Python 3.13 **7,536 passed / 105 skipped**, zero failures and unchanged clean `055ceab8`.
- Exact installed Learning/Generation: **359 passed / one Megatron-bridge skip**;
  separate direct DPO **55 passed / zero skips**.
- Six-wheel independence and both installation orders: **51 commands passed**,
  **12 Diana adapter executions / zero skips**. Protected profile: **eight passed**
  with Apollo and Torch absent.
- Hebe source `9a4b6e47` full matrices with installed V3 peers: **3,070/78** on 3.10 and
  **2,972/94** on 3.13, zero failures and unchanged source.
- Actual small robotics image: exact restoration of **988 provider members**,
  dependency check, real verifier/backend imports, PNG and six legacy helps.
  STATE copied-context validation includes real CPU Torch serialization.

The extra 3.13 STATE skip records missing Torch in that CPU profile; the separate
real-Torch witness covers the same operation. It remains a skip in the full suite.
These checks do not qualify official scientific assets, full simulator images,
CUDA/distributed training or model quality.

V3 P10 passed 17 fault/durability cases and an actual cached Qwen3-4B run/resume
(11 initial dispatches, zero on resume). The holdout 0/0 tie retained the incumbent,
and the next answer 0 remained wrong against 23. No quality improvement is claimed.
Owned process/listener cleanup and exact package identities passed.
Normal corrected-main integration and actual post-main verification remain pending. P0–P10's earlier local M2 engineering decisions are retained, while P11
remains open; no 12/12 full-platform claim is made. M3 remains incomplete.

## Review and historical evidence

The [consolidated review](refactor-626-review/final-skill-review.md) links all
examined slices and exact correction commits. The [machine-readable delivery
record](alpha-system-refactor-delivery.json) retains original main receipts and
adds the corrected candidate. The [earlier delivery narrative](refactor-626-review/historical-delivery-before-v3.md)
is an explicitly historical snapshot, including the former connector failures
and then-unfinished corrections. Those old observations and V2 results are not
rewritten as tests of the corrected pair.
