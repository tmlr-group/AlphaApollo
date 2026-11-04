# Apollo installation, packaging and governance review

This is a preserved detailed review snapshot. Its original findings, candidate ranges and
then-pending statements remain intact. The [consolidated review](final-skill-review.md)
and [current V3 evidence](README.md) record subsequent corrections and validation.
Raw evidence names refer to the retained task archive, not files bundled beside this document.

Review target: `a7697092b32cbdef519597c76f1edda128c7b99e` through
`f0b696cb47b77bed1bf1e69c3481989e0cbeeecd`, with subsequent corrections
reviewed separately. Date: 2026-11-04. This is an AI code review, not human approval.

The composition review identified an actionable installation defect shared with
this slice: the advertised `robotics-services` extra omitted the Core CLI required
by the relocated SAM3 entry point. It was corrected in
`d67992643e17100f9c88b1c699a1792f225a3f03` and checked as described below. No additional
actionable installation/governance defect was established. This correction does
not approve the final integrated candidate's still-separate validation or remote
delivery gates.

## Method and coverage

Read the exact Core `5a7bf834463a7199ec4219a0bcae116c4c1101a6`
`3-review-pr` and `2-implement-and-deliver` skills, review checklist, PR-writing
reference and post-merge procedure. Read Apollo's local policy, validation matrix,
installation guide and the complete selected diff, including surrounding code.

Reviewed `installation.sh`, `pyproject.toml`, `_installed_bootstrap.py`,
`scripts/check_package.py`, `check_wheel.py`, `check_workbench.py`, `check_dev.py`,
`doctor.py`, `check_improvement_loop.py`, the private provider CI composite action
and every affected workflow job, copied OpenPI setup, installation tests and
current/historical setup documentation. Shared mechanism, business composition,
training, interaction and staged image callers received separate agent reviews.

Traced private artifact selection through metadata parsing, name normalization,
duplicate refusal, URI escaping, hash-constrained resolution, same-version
installed origin verification, missing-provider refusal and non-environment
preservation. Read the retained installer harness and its real offline pip cases,
including the already-installed-but-omitted provider case. They preserve actual
same-version retention failure evidence and do not treat a computed hash as
artifact approval. No new successful execution is claimed for that retained run.

Traced the `-I -S` launcher: only known Core package names are admitted, only the
current interpreter's installed directories are considered, nested import errors
are re-raised and failed module initialization is removed from `sys.modules`.
No general site processing or sibling checkout fallback is added. Copied OpenPI
services use the installed CLI contract and retain validator admission.

Checked that base inference does not require the optional presentation/business
peers, the checker installs explicit private wheels, namespace ownership is
checked, the standalone base environment excludes those optional peers, and
packaged web assets are read from the canonical owner. The CI action selects
immutable provider source commits, installs all private providers together,
requires an explicit read token and does not persist credentials. Hosted CI
access/token configuration is not proven by this source review.

Reviewed the 23-file pinned development guidance manifest and scoped policy
redirects. `check_release_governance.py` executed successfully and verified all
23 source hashes plus all six required provider commit ancestry relationships.
Its result is `release-governance-report.json`. This check does not establish
server protection settings or hosted workflow results.

## Authorization and external state

The user explicitly waived independent human review for this task and requested
skill-based review, corrections and ordinary main integration on 2026-11-04.
This task-specific exception is not a human approval and does not modify the
repository's general policy, CI or branch protections. Main must never be
force-pushed or integrated through an administrative bypass.

At review start, Git SSH readback confirmed main `a7697092` and candidate
`f0b696cb`. The GitHub connector still returned 404 for this private repository.
Chrome tab enumeration succeeded after unlock, but page access through the
documented browser and native UI APIs failed. Consequently this record claims
neither a completed server-side overlap search, an actual PR, nor hosted CI
success. External delivery status must be updated from actual later observations.

## SAM3 service-profile correction

The migrated `alphaapollo-sam3` entry point imports
`alphacore_cli.sam3_server`, but the original `robotics-services` extra did not
declare `alphacore-cli`. The exact old/new cold-help reproduction is recorded in
`sam3-profile-repro/report.json` and the composition review. The parent-owned
correction adds `alphacore-cli>=0.1.0,<0.2` to that command-oriented extra and
documents approved local provider-wheel provisioning in the service README.

All 15 existing SAM3 service/command tests passed against the correction's
unchanged bytes before commit; the runner record is
`.refactor/evidence/review/20261104T011146029272Z-sam3-command-profile/result.json`.
The installed follow-up used the frozen `c2c095a4` wheel containing the metadata
correction. `.refactor/evidence/review/sam3-installed-profile-resolved/report.json`
records actual dependency-resolution dry runs: the old extra omits CLI, while
the corrected extra selects the approved CLI wheel. A separate minimal command
environment then installed the corrected Apollo wheel plus that CLI wheel,
passed dependency consistency, ran the actual installed `alphaapollo-sam3 --help`,
and confirmed help did not import Torch, Transformers or MCP. The enclosing
check passed in 2.843 seconds:
`.refactor/evidence/review/20261104T011732493123Z-sam3-installed-extra-network-metadata/`.

This distinguishes full-extra resolver evidence from the actual minimal installed
command test; it does not claim all model dependencies were installed or SAM3
inference/GPU execution occurred. The earlier offline resolver attempt failed
because required ordinary public-package metadata was not cached. Its original
failure remains in
`.refactor/evidence/review/20261104T011708243752Z-sam3-installed-extra-resolution/` and is
not recast as a product failure or a successful installation.

## Reuse and remaining checks

Unchanged installation/packaging paths retain their exact `708854d7` evidence;
the changed service-profile metadata additionally has the scoped evidence above.
The final combined Apollo candidate is now
`055ceab8594e7f474c895ec1d60296c1f2e925c8`, including other review repairs and the
Hebe correction pin. It requires its own final targeted/regression and frozen-wheel
validation, not relabeling older results as a newly tested runtime. Native platform,
official scientific asset and model-quality acceptance remain outside the
supported local engineering conclusion. No issue closure is authorized by this
review record alone.
