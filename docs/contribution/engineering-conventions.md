---
sidebar_position: 2
---

# Engineering Conventions

This guide is for **collaborators and their coding agents**. It covers the non-negotiable rules and daily-work conventions for contributing to AlphaApollo. Internal team mechanics — who reviews whom, mentorship pairings, review SLA, and the named escalation roster — live in [`team-ops.md`](./team-ops.md).

It is **tool-agnostic**: you do not need any particular planning or automation tool to contribute. Follow the conventions below and standard Git/PR practice.

### Rule markers

Each rule is tagged so you know how it is enforced today:

| Marker | Meaning |
|--------|---------|
| **[强制/enforced]** | Enforced now — reviewers reject violations; some checks run in `pre-commit`. |
| **[约定/agreed]** | Confirmed team convention. Automatic enforcement (CI / branch protection) is agreed and will be added; until then it is enforced socially. |

---

## 铁律 / Non-Negotiables

> Violations here block a merge regardless of code quality. Review these before writing a single line.

| Rule | Marker |
|------|--------|
| **Never push directly to `main` or any protected branch.** All changes enter via a PR. | **[强制/enforced]** as policy · **[约定/agreed]** via branch protection |
| **Never edit `third_party/verl`.** It is a read-only pinned submodule. All AlphaApollo customization goes through the extension layer only: subclass / override / inject / register. | **[强制/enforced]** — hard rule in `CLAUDE.md` |
| **Never weaken, skip, or delete tests to get a green run.** Assertion changes must be justified in the PR. | **[强制/enforced]** as policy |

---

## 1. Why: The verl-Parity Contract

AlphaApollo v3 is built on a **pinned, read-only verl submodule** (`third_party/verl`, pinned at a specific SHA from `https://github.com/verl-project/verl.git`). The payoff is large: upgrading verl in the future becomes `git submodule update` plus regression tests instead of hand-resolving 200-file merge conflicts.

The **pass/fail bar** for any change is **behavioral parity**: AlphaApollo's RL training must reproduce the fork's reward curves, advantage estimates, and metrics. This is referred to throughout as the _verl-parity contract_.

Any change that:
- edits `third_party/verl` directly, or
- causes the extension layer to produce different reward / advantage / metrics output from the fork baseline

...is a contract violation and must not merge.

---

## 2. How Work Is Tracked

Pick up work from the project's issue tracker or a task assigned to you, and keep each change small and self-contained — **one logical change per branch and PR** (see Section 4). No specific planning tool is required to contribute.

**Commit scope convention:** the scope field in a Conventional Commit message is the **area** (or an issue number when one exists). Examples:

```
feat(trainer): add CoDaPO advantage estimator extension
fix(env): correct even→odd matching key in sandbox reset
docs(contributing): add engineering-conventions guide
chore(deps): pin tensordict to 0.11
```

> **Note for maintainers (optional).** Core maintainers use an internal planning workflow (GSD) that stores artifacts under `.planning/` and produces commit scopes like `chore(quick-260608-u2w-01)`. **Contributors do not need GSD** — you will simply see those scopes in `git log`, and they are equally valid. If your team does use GSD, route work through the `/gsd-*` commands; everything in this guide still applies unchanged.

---

## 3. Submodule Daily Work

**Initial clone — always recurse submodules:**

```bash
git clone --recurse-submodules https://github.com/tmlr-group/AlphaApollo.git
```

**Existing clone — initialise the submodule if missing:**

```bash
git submodule update --init --recursive
```

**During development:**

- Never `cd third_party/verl` and edit files there.
- If a verl behaviour is genuinely needed: either upstream it (open a PR to the verl project) or implement a workaround in the AlphaApollo extension layer.
- If a verl SHA bump is required (intentional upgrade): that is its own explicit, reviewed PR — separate from any feature work. **[强制/enforced]** as policy

---

## 4. Branch & Commit Conventions

### Branch naming **[约定/agreed]**

Use a `type/short-description` prefix. One branch = one logical change (one PR):

```
<type>/<short-description>

Examples:
fix/wr01-bool-coerce
feat/codapo-advantage
docs/engineering-conventions
```

`type` matches the Conventional Commit types below. Drop personal-name suffixes on shared branches. Long-lived integration branches maintained by the core team may use other schemes (e.g. `migration/verl-submodule`); that does not change the one-branch-one-change rule for feature work.

### Conventional Commits **[强制/enforced]** (lint via pre-commit)

This project uses [Conventional Commits](https://www.conventionalcommits.org/). The scope is the area touched (or an issue number):

| Type | When to use |
|------|-------------|
| `feat` | New feature, endpoint, component |
| `fix` | Bug fix, error correction |
| `test` | Test-only changes |
| `refactor` | Code cleanup, no behavior change |
| `perf` | Performance improvement |
| `docs` | Documentation only |
| `chore` | Config, tooling, dependencies |

Atomic commits: one logical change per commit. Changing code and its accompanying tests in the same commit is fine.

**No `git push -f` to shared or protected branches.** Force-pushing your own unmerged PR branch is allowed; state the reason in the PR description. **[约定/agreed]** via branch protection

---

## 5. PR Conventions **[约定/agreed]**

No `.github/PULL_REQUEST_TEMPLATE.md` exists yet, so fill these fields manually in the PR body (a template will be added — see [`team-ops.md`](./team-ops.md) §5):

- **Issue / task link:** the issue or task this PR addresses, if any
- **Constraint touched:** state which constraints are relevant — especially anything that touches the verl-parity contract or `third_party/verl`
- **Self-test results:** paste local test output (see Section 9)
- **Verl-purity check:** confirm `git diff --quiet third_party/verl` exits 0

Keep PRs small and single-purpose. One PR = one feature, one finding fix, or one self-contained change.

**Merge strategy:** squash merge (keeps `main` linear), merged by a maintainer. Authors do not self-merge. **[约定/agreed]**

---

## 6. Code Review

### Severity taxonomy

Every review comment must carry one of these prefixes so the author knows what blocks the merge:

| Prefix | Meaning |
|--------|---------|
| `[Blocker]` | Must be fixed before merge. The PR cannot land with this unresolved. |
| `[Should]` | Should be fixed, or document a deliberate "won't fix" reason in the PR. |
| `[Nit]` | Optional polish. Author decides. |

### Author response protocol

- Reply to every review comment before requesting re-review.
- On a fix: reply "done — [commit link]".
- On disagreement: explain the reason and `@mention` the reviewer.
- Authors must NOT self-resolve an unresolved `[Blocker]` comment — only the reviewer who raised it (or a maintainer) may resolve it.

### Approval requirements **[约定/agreed]**

- At least one reviewer from the relevant code-owner area must approve.
- Changes touching the verl-parity contract (the extension layer, advantage estimator, reward manager) require the area lead's explicit approval.

### Escalation

Reviewer and author cannot agree → escalate to area lead → still unresolved → project coordinator. See [`team-ops.md`](./team-ops.md) for the named roster behind these roles.

---

## 7. Testing

- Every bug fix or finding resolution must ship a **regression test** that turns RED if the fix is reverted. **[强制/enforced]** as policy
- Never weaken test assertions to get a green run. If an assertion legitimately needs to change, justify it in the PR.
- Run the relevant tests locally before pushing and paste the results in the PR description.

---

## 8. Local Run & Validation

### Setup

```bash
bash installation.sh
pre-commit install        # installs ruff v0.11.4 hook — run ONCE after clone
```

### Conda environment caveat

**IMPORTANT:** Some tests require the dedicated `verl` conda environment. Running them under the `base` or `alphaapollo` environments resolves `alphaapollo` to a **different fork checkout** and produces false failures. Always select the `verl` conda env for running tests:

```bash
conda activate verl
```

### Verification Contract — 核心功能必跑门禁

This is the project's **fixed, stable verification set**. It is defined once and maintained long-term — it is **NOT** rewritten per release. It is the executable form of the Definition of Done (Section 11) and the exact gate CI will run once `.github/` is set up. **[强制/enforced]** as policy · **[约定/agreed]** via CI

Tests are tiered by the resources they need, so you run only what your machine supports. **Tier 0 must pass on every PR.**

#### Tier 0 — Always, every PR (CPU-only, fast, deterministic)

Run in the **`verl` conda env** (see the caveat above — wrong env = false failures):

```bash
conda activate verl
pre-commit run --all-files                 # ruff lint + format
git diff --quiet third_party/verl          # verl submodule untouched (see note below)
pytest tests/poc-scaffold/ tests/trainer/  # core-logic gates (GPU-free by design)
python -m alphaapollo.trainer.drift_check  # fork↔verl drift guard
```

Tier 0 covers every core capability that does not require a GPU:

| Core capability | Gating test |
|-----------------|-------------|
| verl-parity — GRPO advantage numerical equivalence (fork vs verl 0.9) | `poc-scaffold/test_advantage_equivalence.py` |
| verl-parity — reward migration (REWARD-01/02/03) | `poc-scaffold/test_reward_migration.py` |
| verl-parity — CoDaPO advantage + algorithm metrics | `trainer/test_codapo_parity.py`, `trainer/test_algos_metrics.py` |
| 每step一行 data contract (DataProto through `fit()` non-train segment) | `poc-scaffold/test_dataproto_format.py` |
| rollout assembly (TokenOutput→DataProto, sync→async bridge) | `poc-scaffold/test_rollout_assembly.py` |
| input dataflow (dataset → `_get_gen_batch` → `multi_turn_loop`) | `poc-scaffold/test_input_dataflow.py` |
| entry path + injection wiring | `trainer/test_phase4_wiring.py`, `trainer/test_phase2_symbols.py`, `trainer/test_validate_port.py`, `poc-scaffold/test_entrypoint_import_smoke.py`, `poc-scaffold/test_api_surface.py` |
| weight-sync call order (GPU-free proof) | `poc-scaffold/test_weight_sync_order.py` |
| fork↔verl drift guard | `tests/research/test_drift_check.py` + `alphaapollo.trainer.drift_check` |

**Submodule-purity note:** `git diff` (bare, no path) exits 0 and does NOT inspect the submodule working tree — always use `git diff --quiet third_party/verl` (with the path). `git submodule status` alone also misses a dirty working tree. A dirty submodule always blocks; a changed pinned SHA is allowed only for an intentional, reviewed verl upgrade in its own explicit PR.

#### Tier 1 — Environment & integration (CPU, optional deps / Docker)

Run when you touch environments, tools, sandbox, or benchmark loaders:

```bash
pytest tests/research/            # auto-skips what your box lacks
pytest tests/research/ -m docker  # only if a Docker daemon is available
```

These self-guard with `pytest.importorskip` (`openai` / `datasets` / `terminal_bench` / `torch`) and `@pytest.mark.docker`, so missing optional deps or Docker **skip cleanly** rather than fail. Covered: base env, CLI-sandbox, terminalbench, pinchbench, swebench loaders, held-out splits, agent, context/adapters, checkpoint warm-start, and the Phase-1 end-to-end smoke.

> If you change environment / tool / sandbox code, Tier 0 alone is not enough — the relevant Tier-1 tests (with Docker where applicable) must pass too.

#### Tier 2 — GPU / hardware-gated (NOT a per-PR gate)

These cannot run without a GPU and are **out of scope for the per-PR gate** (hardware is currently unavailable — see `CLAUDE.md` constraints):

- Real weight sync, `dp_actor` forward, real vLLM token generation
- **Full behavioral-parity run** — actual reward curves / advantage / metrics reproduced against the v2 fork baseline

Tier 0 proves parity **numerically and structurally** (advantage equivalence + reward migration + wiring); it does **not** prove the full end-to-end reward curve. End-to-end parity is verified at **major-update / verl-SHA-bump time** and recorded in a dated run_book (see Section 13), which doubles as the parity evidence for that release.

### Behavioral parity

"Behavioral parity" means the RL training produces reward curves, advantage estimates, and metrics that match the v2 fork baseline. This is the project's pass/fail bar. State explicitly in the PR whether your change affects (or is isolated from) the parity-sensitive path.

---

## 9. Agent-Collaboration Rules

When a coding agent (e.g. Claude Code / another LLM agent) contributes code:

**What an agent must NOT do autonomously:**

- Push to `main` or any protected branch
- Edit any file under `third_party/verl`
- Self-resolve an unresolved `[Blocker]` review comment
- Weaken or delete tests

**How to give an agent the right context:**

1. Point it at `CLAUDE.md` (project instructions) — it contains the hard constraints.
2. Point it at this `engineering-conventions.md` — it contains the contribution rules.
3. Feed it the relevant repo facts and the issue/task description so it works from ground truth, not training-data assumptions. (Maintainers using GSD can additionally point it at `.planning/` for current phase/state.)

**Reviewing agent-generated PRs:**

Agent-generated PRs are held to the same bar as human PRs. A human must own and approve the final merge. The same `[Blocker]`/`[Should]`/`[Nit]` taxonomy applies. Pay extra attention: agent output often looks plausible while quietly drifting from intent — verify behavior, not just readability.

**Co-author attribution for agent-assisted commits:**

Add a `Co-Authored-By` trailer so authorship is transparent:

```
Co-Authored-By: Claude Sonnet 4.6 <noreply@anthropic.com>
```

---

## 10. Secrets & Data

- Never commit API keys, tokens, or credentials. Use a gitignored `.env` file.
- Never commit datasets, model checkpoints, or large binary files to the repo.
- Key env vars are listed in `CLAUDE.md` (Technology Stack → Configuration).

---

## 11. Definition of Done

A PR is ready to merge when ALL of the following are true:

- [ ] **Verification Contract Tier 0 green** (Section 8) — run in the **`verl` conda env**: `pre-commit run --all-files`, `git diff --quiet third_party/verl`, `pytest tests/poc-scaffold/ tests/trainer/`, `python -m alphaapollo.trainer.drift_check`
- [ ] **Tier 1 green** if you touched environment / tool / sandbox code (`pytest tests/research/`, plus `-m docker` when a daemon is available)
- [ ] Linked to an issue/task — PR body references it (if your workflow uses one)
- [ ] Behavioral parity considered — PR body states whether the change is on the parity-sensitive path and what testing was done
- [ ] PR fields filled — issue/task link, constraint touched, self-test results, verl-purity result

---

## 12. Copy-Pasteable Templates

### Conventional Commit message

```
feat(trainer): implement AlphaApolloRayPPOTrainer extension with lean fit()

- Subclass RayPPOTrainer; override fit() to inject TrajectoryCollector
- No edits to third_party/verl — customization via subclass seam only
- poc-scaffold 25-test gate green (verl conda env)

Co-Authored-By: Claude Sonnet 4.6 <noreply@anthropic.com>
```

### PR description skeleton

```markdown
## Summary

<!-- One sentence: what this PR does and why. -->

## Issue / Task Link

<!-- The issue or task this PR addresses, if any. -->

## Constraint Touched

<!-- Which constraints are relevant?
     - Does this touch the verl-parity contract? (reward, advantage, metrics path)
     - Does this touch third_party/verl? (must be NO for any non-upgrade PR)
     - Which non-negotiable from engineering-conventions.md applies? -->

## Self-Test Results

<!-- Paste local test output, e.g.:
     pytest tests/poc-scaffold/ → 25 passed
     pre-commit run --all-files → Passed
     git diff --quiet third_party/verl → exit 0 (clean) -->

## Behavioral Parity

<!-- State whether this change is on the parity-sensitive path.
     If yes: what testing was done to verify reward/advantage/metrics are unchanged? -->

## Checklist

- [ ] Tests green (verl conda env)
- [ ] pre-commit clean
- [ ] `git diff --quiet third_party/verl` exits 0
- [ ] PR fields filled above
```

### Review comment examples

```
[Blocker] `compute_codapo_advantage_v3` mutates `data.batch` in place after returning
the 2-tuple — the caller will read a stale value. Fix the side-channel write or document
the contract explicitly before merge.

[Should] The `_compute_codapo_core` helper imports `torch` at module level but the
containing module is imported in CPU-only paths. Move to a lazy import or add an
explicit `torch` availability check.

[Nit] Variable name `wt` on line 42 could be `codapo_weight` for clarity — readers
unfamiliar with CoDaPO won't know what `wt` refers to.
```

---

## 13. Reproduction Run_books **[约定/agreed]**

The Verification Contract (Section 8) proves correctness on CPU. **Full end-to-end behavioral parity** (real reward curves / advantage / metrics on GPU) is verified separately and captured in a **dated, point-in-time run_book** — a command-first operator playbook for reproducing one specific training or eval workflow.

Run_books are **perishable by design**: each is a frozen snapshot, not a living document. Do not edit old ones — write a new one.

- **When to write a new one:** at a verl submodule **SHA bump**, a major dependency/model change, or a milestone — anything that invalidates reproduction. (Tie it to what breaks reproduction, not to a calendar.)
- **What it contains:** which config for which goal, required env vars, smoke → full progression, preflight checks, expected output, and the reproduced **parity numbers** — so the run_book doubles as that release's parity evidence.
- **Required header:** `Last verified: <date> / <commit> / <env>` plus a named owner.
- **Location:** `docs/runbooks/<workflow>-<commit-or-date>.md`.

The CPU-reproducible portions of a run_book should eventually be wired into the CI smoke (see [`team-ops.md`](./team-ops.md) §5) so they cannot silently rot.
