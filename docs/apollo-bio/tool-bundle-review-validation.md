# Scientific tool bundle review validation

Current delivery: PR #595. Xuan approved the #507 integration/readiness review;
#587 is closed with the [published mapper report](https://github.com/tmlr-group/AlphaApollo/issues/530#issuecomment-5966830168).

## Original validation — 2026-10-01

Reviewed PR: #590, source head `cd8bb19ae548b9710c11bb1b2354af796e37656b`.
Target Bio revision: `c137b528596c8828989834c838684b76930717f1`.
Validation date: 2026-10-01. These are engineering checks, not biological admission.

## Repairs

- Model acceptance now checks all retained Environment steps when an external
  model groups multiple tool calls into one turn. Before the fix, a real six-tool
  DeepSeek run was incorrectly marked incomplete because only three final steps
  were counted. Regression coverage also rejects truncation in an earlier call.
- File verification, bounded reads and matrix snapshot staging share one streaming
  reader. Every consumer exhausts it before publishing bytes, so regular-file,
  size and digest validation stay in one place. Matrix decoding remains sandboxed.

## Executed evidence

A registered Pi session using `deepseek-flash` through the DeepSeek API completed
all six scientific tools in 24.17 seconds. It used constructed inputs, the checked-in
prompt and only the granted tools. Pathway enrichment consumed the DE artifact
returned in that episode. The CLI reported `model_execution_passed` after checking
complete model-visible scientific JSON for every retained tool step.

The real container suite passed both tests in 32.71 seconds: two-run replay/native
comparison and malformed-input policy/cleanup. Images were built from this PR:

- Analysis: `sha256:61deca13fddef63b19efe693e1e83f973879363782d4e7b512b130651911f752`.
- Retrieval: `sha256:75cf0762737b1fb185a9fa63c522c8a2b717b0329701091327fc550ffa9e070e`.

Replay retains original artifacts and receipts. Native numeric comparisons use
`rtol=1e-6`, `atol=1e-8`; failure checks verify unchanged sandbox restrictions.
Raw inputs and model trajectories are operator-retained, not committed.

## Captured-input status — 2026-10-01

The October 1 inspected K562 manifest matched H5AD bytes with numeric feature IDs.
Captured-input admission needed a matching named-gene manifest and pathway
reference. The October 3 checks below complete this engineering acceptance with
a matching capture and registered GPT-5.6 Sol execution.

## Issue #507 / #587 audit — 2026-10-03

Integration source: merged #590 at `d5603aafe38581d811656c2e84e518f45ec2017d`.
#320 was closed as superseded by that delivery. Its retrieval implementation and
follow-up fixes retain their original source commits through
`ca5b18246cef4515cf56efb4161d94f271b7c749`. The local #595 worktree now includes
that implementation and the six-tool composition, adapted to the current shared
runtime. No new retrieval engine is introduced.

The snapshot API uses `bio_retrieve` with `evidence_kinds`; optional online
research uses `bio_database_retrieve` with `sources`. Regression checks reject
mixing the contracts and keep both out of the default CORE grants. Online source
activation, rate limits, error retries and cached-response replay retain their
existing owners.

Current integration checks: 1,163 passed and 16 skipped across Bio execution/tools,
preparation/examples, Podman CLI/backend, shared Environments and external
MCP/runtime compatibility. Interface/database/mapper checks passed 44 tests.
The model-thinking CLI/runtime regression checks passed another 15 tests after
adding the optional `--thinking` selection. Ruff check, format check (687 files),
schema generation, compilation and `git diff --check` passed on the current tree.

The actual-image check passed both constructed-input replay/native comparison
and failure isolation/cleanup tests in 97.88 seconds. Podman 3 compatibility now
resolves the running container's immutable image ID before its manifest digest
when `ImageDigest` is unsupported. Mutable names and malformed image IDs fail.
The dedicated Podman regressions passed 54 tests.

A retained K562 capture also passed the real-image, six-tool two-run replay and
upstream-native comparisons in 125.88 seconds. It contains 125 candidates and
a 1,008-by-2,000 matrix with named genes, finite nonnegative predictions and
matching original manifest/matrix hashes. The existing bound 49-set Hallmark
profile is preserved. Retrieval uses two prepared PubMed bibliographic records
for PPIA, with snapshot digest
`sha256:cb812a9018532da777e1193231a583ea6c68fc0c91080cb29fb7c32a3ff76f3e`.
The captured bundle config digest is
`sha256:95c37edbdd666f5b692c93ba0584b1ffe40c999c9a13e7f997c37173cb354683`.

The default-parameter regression reproduced a 1,800,781-byte DE result with
12,500 rows (`top_n=100` across 125 candidates). Its sandbox's unrelated 1 MiB
default rejected the valid output. Bundle composition now passes its existing
configured observation-stream budget to the analysis suite's result bound.
The default bundle budget remains 2 MiB; the public DE default, numeric recipe,
shared Environment ceiling and generic sandbox defaults are unchanged.
Scripted replay now omits the DE override and exercises that public default.
The corrected captured six-tool replay/native test passed in 138.93 seconds;
21 bundle lifecycle/replay tests and 144 analysis/sandbox/MCP/CLI tests passed.
Ruff, formatting, compilation and whitespace checks also passed.

The repaired captured model acceptance passed through the registered
`codex_via_pi` / OpenAI Codex GPT-5.6 Sol session at medium thinking in
170.81 seconds. All six tools returned exit code zero with complete matching
model-visible scientific JSON. DE retained 12,500 rows, and pathway enrichment
retained 1,250 rows using that session's returned DE artifact ID. Exactly six
tool calls were made. The canonical incremental trajectory is operator-retained.

Current images:

- Analysis: `sha256:ea05d58a09bde8b8121b259bdc7598b696bd4df3ee82a1d1c5f830628fb0277c`.
- Retrieval: `sha256:544960435e57f6c8255a394a5e8ac2ec8241e80f0d855a3b825303d271da57f0`.

The available-environment full suite recorded 4,308 passed, 247 skipped and five
failures: the candidate descendant-start timeout check, unavailable CGAL image,
and three missing torch/verl/DPO configuration dependencies. The descendant
test also failed in isolation. Three torch-dependent collection modules were
excluded from that run because torch is absent.

### Six-tool clarity and cleanup review

The #507 six-tool review removed duplicate pathway-profile validation and uses
`contextlib.ExitStack` for model/replay cleanup. Environment cleanup now runs
after initialization/socket failures and when runtime/socket closure raises;
cleanup errors remain visible. Six failure-path regressions were added.
The focused configuration/runtime/replay suite passed 31 tests. The related
Bio, Environment, sandbox and external-runtime suite passed 1,170 tests with
16 skips in 47.17 seconds. Ruff check and format passed for all 13 bundle
implementation/test files; the implementation diff removes four net lines.
The retained K562 capture also passed six-tool actual-image two-run replay and
native-reference comparison in 133.29 seconds, without a model or GPU call.

### Closure and approval status — 2026-10-03

- #587 is closed. The unchanged head was independently refit from 60 TRAIN
  samples; coefficient maximum difference was `6.329030181884132e-18`.
  Five-fold TRAIN CV RMSE was `0.0027982428938521397`, versus fold-TRAIN mean
  baseline `0.0031919097259511305`. All 3,300 blocks and the 600-block bank
  passed verification; reconstructed scores differed by at most
  `8.673617379884035e-18` and ranks were identical. Matched-sampling checks
  at 8/16/24/48 blocks passed. Frozen TEST scoring returned Recall@Budget
  `30%` and Recall@FDR `8%`, versus the legacy head's `26%` and `10%`.
  The complete 50-Hallmark results and provenance are in the
  [published #530 report](https://github.com/tmlr-group/AlphaApollo/issues/530#issuecomment-5966830168).
- #507 phase A is closed: Xuan approved grants, integration and readiness and
  waived the additional reviewer and source/dependency admission gates.
  Runtime access and configured KEGG permission checks remain enforced.
  Captured registered-model execution passed as
  recorded above. The user authorized
  sending captured candidate/statistical evidence and public citations to
  OpenAI Codex GPT-5.6 Sol/medium on 2026-10-03. The registered session returned
  `external_error` in 3.70 seconds with zero scientific tool calls and zero
  reported tokens. Two data-free diagnostic requests identified authentication
  refresh failure. Synchronizing the same account's current local Codex cache
  through Pi's locked credential store restored authentication; both the native
  readiness check and a data-free `OK` inference passed. The original Pi cache
  was backed up with mode 0600.
  The subsequent captured session completed in 136.58 seconds: inspection,
  feature lookup, QC and retrieval passed; DE failed twice with
  `invalid_tool_output`, and pathway enrichment was dependency-blocked. Both DE
  requests omitted `top_n`, selecting its default 100; the earlier passing
  scripted replay explicitly selected 20. The measured result-bound defect and
  default-parameter repair are recorded above. Both attempts
  retain their canonical trajectories in separate operator run directories.
- #596 independent research delivery: `hypothesis_loop_v1` now has a locked
  round journal, immutable run/round/nonce binding, one execution claim,
  exact observation checks and public-record handoff. YAML tool attempts
  default to 20 per Agent inference; fixed STATE rounds include the scout.
  Version 3 configurations without the protocol retain their existing digest.
  Live acceptance passed on 2026-10-03: one scout and two fresh Agent
  allocations completed, both research rounds closed with three tool attempts.
- Required boundary review: @RuiqiuWang and @XuanLi728, coordinated by @ZYM66.

Closure status: #587 closed; #507 closed with Xuan's acceptance;
#596 live acceptance passed; its required boundary-review approvals remain open.

### Research protocol and trajectory follow-up

The opt-in version 3 [research composition](research-protocol.md) adds a locked
plan, one STATE execution claim, exact returned-value interpretation and a fresh
Agent session per round. Tool attempts default to 20 and are configurable in
YAML; inference charging remains in the existing ledger. The protocol module
lives beside scientific tools to keep the standalone MCP entry point importable.

Related Bio/Environment/sandbox/external-runtime tests passed: 1,316 passed,
16 skipped in 48.32 seconds. A subsequent 14-test journal run also passed,
including independent spawned processes competing for one execution claim.
Canonical recorder regressions retain full requests/responses, supplied
reasoning, tool observations and timeout trajectories. Shared YAML composition,
byte limits, no-protocol digest compatibility and publication-failure charging
passed. Ruff check and format checks across `alphaapollo` and `tests`, schema
export, compilation and whitespace checks passed.

The focused broader-environment check passed 37 tests, including descendant
cleanup. Four checks require environment repair: CGAL image access, torch,
verl, and verl's Hydra configuration. Live GPU/model protocol acceptance passed;
see [the sanitized validation record](research-protocol-validation.md).
