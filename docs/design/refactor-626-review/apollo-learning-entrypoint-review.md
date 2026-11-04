# Adjacent Learning entrypoint review

This is a preserved detailed review snapshot. Its original findings, candidate ranges and
then-pending statements remain intact. The [consolidated review](final-skill-review.md)
and [current V3 evidence](README.md) record subsequent corrections and validation.
Raw evidence names refer to the retained task archive, not files bundled beside this document.

Date: 2026-11-04. Reviewer: Apollo composition agent, independently of the Hebe implementation owner.

This bounded follow-up reviews the old Apollo Learning API against the canonical Hebe entrypoints after the direct DPO namespace regression was identified. It follows the already-read review skill and checklist at Core `5a7bf834463a7199ec4219a0bcae116c4c1101a6`. This is a substantive source review, not a claim of native GPU training acceptance.

## Examined revisions and scope

- Apollo baseline: `a7697092b32cbdef519597c76f1edda128c7b99e`.
- Apollo reviewed candidate: `c2c095a4716b53a729da37f14ca29275e1759095`, clean.
- Hebe direct-DPO repair: `4bb560cc07e318f790034c8418fee1a348d71ca7`, clean during both reproduction commands.
- Core presentation: delivered `bd7cd59e770381d6cf0a1f57648327bfaad4b8dc`.

Read the relevant complete functions and their callers in:

- Apollo `learning/_cli_compat.py`, `learning/off_policy/main_off_policy.py`, `learning/on_policy/main_on_policy.py`, `learning/on_policy/main_on_policy_hf.py`, and `learning/off_policy/pretrain/main_pretrain.py`.
- Apollo `learning/off_policy/algorithms/dpo.py`, pretrain package/base/architecture facades, `learning/export/__init__.py`, and the Learning dependency extra.
- Hebe `integrations/verl/off_policy.py`, `integrations/verl/dpo.py`, `integrations/verl/hf_training.py`, `integrations/verl/hf_task_runner.py`, and the HF rollout configuration reads.
- Hebe `integrations/apollo/training.py`, `integrations/megatron/main_pretrain.py`, and the Megatron base exports.
- Core CLI `off_policy.py`, `hf_training.py`, `native_training.py`, and `pretraining.py`.
- Existing and changed tests: Apollo `tests/learning/test_canonical_training.py`, `test_legacy_training_cli.py`, and `off_policy/test_dpo_wiring.py`; Hebe `test_legacy_off_policy_namespace.py`, `test_hf_training.py`, `test_training_entry.py`, `test_mock_pretrain_runtime.py`, and the new direct-DPO native CPU/loss and invalid/conflicting-objective cases in `4bb560c`.

The original launcher/DPO/pretrain functions and exports were read with `git show a7697092:PATH`. Candidate entry functions were read with `cat`/`sed`; configuration consumers and tests were located with `rg`. The repair diff was read with `git show 4bb560c -- alphahebe/integrations/verl/dpo.py tests/integrations/verl/test_mock_off_policy_runtime.py tests/integrations/verl/test_offline_dpo_core.py`.

## Confirmed additional finding

**P2: Preserve the context of relative OmegaConf interpolation when translating legacy DPO configuration.**

At Hebe `alphahebe/integrations/verl/off_policy.py:67`, copying `raw[key]` from `alphaapollo` into `alphahebe` changes the parent of a relative interpolation. For example:

```yaml
alphaapollo:
  desired_beta: 0.7
  dpo:
    beta: ${..desired_beta}
```

The original Apollo DPO reads `alphaapollo.dpo` directly (baseline DPO lines 297 and 304), so this valid configuration yields beta 0.7. After `normalize_training_namespace`, accessing `alphahebe.dpo.beta` raises `InterpolationKeyError`: `desired_beta` remains under `alphaapollo`. If the configuration also contains `alphahebe.desired_beta: 0.1`, conversion silently changes the effective beta to 0.1 without a namespace-conflict error. This reaches both off-policy dispatch and the newly repaired direct DPO entries, before model allocation is needed.

Two read-only reproductions ran with the existing `hebe-cpu` Python through `run_check.py --light`, using clean Hebe `4bb560c` and no environment mutation:

- `.refactor/evidence/review/20261104T011801558192Z-adjacent-learning-relative-config`: prints the original 0.7, then reproduces the missing-key exception. The failed exit is the expected defect witness.
- `.refactor/evidence/review/20261104T011848692304Z-adjacent-learning-relative-silent-value`: asserts the original 0.7 becomes 0.1 while the caller remains unchanged. The passing exit confirms the unintended value change.

Both receipts include the full executable command, output, clean revision, and unchanged-content fingerprint. The finding was sent immediately to the root and Hebe owner. The repair should preserve lazy interpolation semantics and the original lookup context, with both missing and conflicting same-named sibling cases covered; eagerly resolving every configuration value is not an equivalent fix.

## Other reviewed boundaries

- The direct-DPO patch normalizes before objective validation in both `run_dpo` and `build_dpo_trainer`. Its new tests exercise actual DPO loss and reference-free policy through the native CPU seam, plus invalid/conflicting input before native imports. No further defect was found in that four-line patch itself.
- The ordinary off-policy entry already normalizes before selecting SFT versus DPO; the legacy override adapter preserves explicit custom-config paths for canonical normalization. The Learning extra supplies the Core training CLI dependency.
- HF reads the unchanged generic trainer/actor/data configuration and retains device migration, reward migration, explicit NCCL setting precedence, and HF runner selection. It does not rename an `alphaapollo` training namespace.
- Native on-policy training retains the `alphaapollo` configuration fields and passes the same config through the existing device/reward migration to the native runner. Provenance and public runtime checks are explicit preconditions.
- Apollo's zero-argument pretrain entry supplies Core's selector callback to Hebe's keyword-only operation. Existing ordinary selectors and dataset fallback remain. The obsolete converter/load-HF options are rejected explicitly by the compatibility wrapper rather than silently ignored. Base contracts retain their original export list; the already-fixed architecture registry export/import-order issue is not duplicated as a new finding.

No additional concrete regression was found in these adjacent HF/native/pretrain paths. This conclusion is limited to the described entrypoint/configuration review; no CUDA, distributed, official checkpoint, or Megatron GPU execution was attempted.

## Independent repair review and closure

The Hebe owner froze the interpolation repair in clean commit `9a4b6e47f616461f4d5f6ff048a8dbc2333ddcac`, directly after the public-entry repair `4bb560c`. I independently read the complete repair and regression-test diffs before rerunning checks.

Missing canonical OmegaConf keys now reference the original legacy node through an absolute lazy interpolation. The original node keeps its relative lookup context. Repeated normalization recognizes the alias it generated and does not reverse its direction, preventing an alias cycle along `main_entry` → `run_dpo` → `build_dpo_trainer`. Explicit pre-existing canonical values retain the previous conflict/ownership rule. Dictionary inputs remain on their original path.

Independent checks on the clean frozen revision, with no source or environment mutation:

- `.refactor/evidence/review/20261104T012712551531Z-independent-dpo-normalization-repair`: all **6** namespace tests passed, covering dispatch, raw lazy values, caller ownership, read-only/struct flags, conflict rejection, canonical ownership, relative/nested references, and three successive conversions.
- `.refactor/evidence/review/20261104T012712541330Z-independent-dpo-original-repros-repaired`: both original counterexamples now preserve beta 0.7 through three conversions; changing the original dependency updates the canonical value to 0.8; a canonical write updates the shared node to 0.9; the caller's configuration remains 0.7.

The new owner tests were also examined: they extend actual CPU fit/loss checks to all three public entries with legacy relative values and conflicting same-named canonical sibling values. Those owner checks are recorded separately in `.refactor/evidence/hebe/20261104T012547124080Z-review-relative-dpo-public-boundaries` and are not represented as independent executions here.

**The reported relative-interpolation finding is closed by `9a4b6e4`; no blocking introduced defect was found in this bounded repair review.** Both independent receipts recorded tracked-content SHA256 `79ddf2caf480086b617129764754aac640dd309de3377e22532c348cb50840de` and unchanged source during execution. Broader full-suite and final combined-delivery acceptance remain the root's separate gates.
