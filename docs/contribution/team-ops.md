---
sidebar_position: 3
---

# Team Operations

> **INTERNAL DOCUMENT** — This file covers team mechanics: who reviews whom, mentorship pairings, review SLA, and the named escalation roster. Public engineering rules (commit conventions, verl-parity contract, testing, agent collaboration) live in [`engineering-conventions.md`](./engineering-conventions.md).

---

## 1. CODEOWNERS-Mapping Intent **[约定/agreed]**

No `.github/CODEOWNERS` file exists yet. Until it is committed, this mapping is enforced **socially, not automatically**. The intent is:

| Directory / Area | Owner(s) |
|-----------------|----------|
| `alphaapollo/trainer/` — core extension layer, advantage estimator, parity contract | Tangyu Jiang (postdoc; v2 training author), Tian Cheng (deep v2 knowledge) |
| `alphaapollo/core/environments/` — environment managers and sandbox wrappers | Xiangyu Lu (broad engineering experience) |
| `third_party/verl` — submodule pin | Senior reviewer required; any SHA bump must be an explicit, standalone PR approved by the area lead |
| `docs/` | Any contributor; no approval gate beyond normal PR review |
| All other paths | Relevant area lead as assigned by project coordinator |

**Verl-parity contract changes** (anything touching reward, advantage estimator, metrics pipeline) require the relevant area lead's **explicit written approval** before merge, even before branch protection is automated.

---

## 2. Mentorship Pairing

Newer contributors are paired with a designated senior reviewer who shepherds their PRs — providing quality feedback and growth support.

| Contributor | Mentor |
|-------------|--------|
| Ruiqiu Wang (2nd year) | Tangyu Jiang |
| Jinbo Hu | Tian Cheng |
| Jiaxuan Liu | Xiangyu Lu |
| Shiyang Liu | Xiangyu Lu |

Mentors are expected to respond within the review SLA (see Section 3) and to provide substantive feedback, not just approve.

---

## 3. Review SLA

| Role | Response window |
|------|----------------|
| Assigned reviewer | 1 working day after PR is marked ready for review |
| Mentor (for paired contributors) | 1 working day |
| Area lead (for parity-contract changes) | 2 working days |

If a reviewer cannot meet the SLA (e.g. travel, deadline), they must reassign or ask the project coordinator to assign a substitute before the window expires. New contributors should not be left waiting.

---

## 4. Escalation Roster (Named)

The generic "reviewer → area lead → project coordinator" chain in [`engineering-conventions.md`](./engineering-conventions.md) maps to:

| Generic role | Person |
|-------------|--------|
| Project coordinator (final arbiter) | Zhanke Zhou |
| Area lead — trainer / parity contract | Tangyu Jiang |
| Area lead — environments / sandbox | Xiangyu Lu |
| Area lead — research / benchmark | Tian Cheng |

**Escalation path:** reviewer and author cannot agree → escalate to the relevant area lead → still unresolved after 2 working days → Zhanke Zhou makes the call.

---

## 5. Automation Backlog **[约定/agreed]**

The following items are **confirmed** and will be committed under `.github/` to automate the enforcement of this guide. None of this exists today — implementation is pending, but the direction is agreed (not an open question).

| Item | Description |
|------|-------------|
| `.github/CODEOWNERS` | Translate Section 1 of this doc into the GitHub CODEOWNERS format |
| `.github/PULL_REQUEST_TEMPLATE.md` | Encode the PR-description skeleton from `engineering-conventions.md` Section 12 as an auto-populated template |
| CI: verl purity gate | `git diff --quiet third_party/verl` — exit non-zero blocks merge |
| CI: test gate | `pytest tests/poc-scaffold/ tests/trainer/ tests/research/` — all green required |
| CI: drift check | `python -m alphaapollo.trainer.drift_check` — exit non-zero blocks merge |
| CI: lint gate | `ruff check .` and `ruff format --check .` — matches local pre-commit hooks |
| CI: import hygiene | `grep -r "from verl" alphaapollo/` (or equivalent) to catch direct verl imports that bypass the extension layer |
| Branch protection | Enforce: require PR, require CI green, require CODEOWNERS approval, no force-push to `main` |

Until these are automated, the same checks are enforced as social and policy requirements (see `engineering-conventions.md`).
