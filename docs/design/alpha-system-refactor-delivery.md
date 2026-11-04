# Issue 626 delivery record

The ownership migration and subsequent package-boundary changes have merged.
The current selected profile, artifact manifest, readiness decision and remaining
Linux/NVIDIA acceptance are maintained in Core's [pre-server validation record](https://github.com/tmlr-group/AlphaCore/blob/main/docs/refactor/pre-server-validation.md).
Use the [selected combination](https://github.com/tmlr-group/AlphaCore/blob/main/combinations/626-training-cleanup.json) and [package installation guide](../environments/package-combinations.md)
when its scope is approved; the historical V3 artifacts below are for reproducing their
recorded checks.

| Completed package-boundary delivery | Verified merge |
| --- | --- |
| Core [PR #3](https://github.com/tmlr-group/AlphaCore/pull/3) | `5a6725ac3e3cd7a520da7f08ba02ea7c68ae3884` |
| Diana [PR #136](https://github.com/tmlr-group/AlphaDiana/pull/136) | `3bc3e6f5bfdace0d4f626e634103a6775fb9be22` |
| Hebe [PR #65](https://github.com/tmlr-group/AlphaHebe/pull/65) | `d83f4bc69df92bf17fcac7ab72ba065b9eae5692` |
| Apollo [PR #649](https://github.com/tmlr-group/AlphaApollo/pull/649) | `7894124942d77a95288338e1657c890560b475a3` |

The bounded actual-main package checks passed 110 cases with zero skips. The
package-boundary Core hosted run passed 17 jobs; Hebe's six hosted jobs stopped
before tests because private Core read credentials were unavailable. No exact-main
Apollo or Diana hosted run was observed in that delivery snapshot. These are
specific observations, not a claim that every later hosted run is green.

The historical records below preserve their then-current pending states. They
are superseded for delivery/navigation, not relabeled as executions on newer
artifacts. M3 and issue #626 remain open; no scientific or P10 quality improvement
is claimed. New preparation fixes have their own acceptance in the canonical
Core record.

## Historical V3 candidate snapshot

Date: 2026-11-04, Asia/Hong_Kong. This historical V3 candidate used Apollo
`055ceab8594e7f474c895ec1d60296c1f2e925c8` with Hebe
`9a4b6e47f616461f4d5f6ff048a8dbc2333ddcac`. The complete six-artifact identities
and measured results are in the [V3 review record](refactor-626-review/README.md)
and [evidence index](refactor-626-review/evidence-index.json).

All six substantive review findings are repaired and independently re-reviewed.
The user explicitly waived a human reviewer for this task and authorized skill
review, corrections and ordinary integration. This does not change general policy,
server requirements or permission to force-push. No human-review wait remains.

## Historical V3 pre-merge main and candidate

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

## Historical corrected-candidate validation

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
