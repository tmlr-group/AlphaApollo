# Text Opt Main Runtime Integration Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Move the existing TextGrad, GEPA, and SkillOpt integration onto current `main`, route task evaluation through the Reasoning `AgentRuntime` trajectory contract, and close the validation gaps reported on PR #140.

**Architecture:** Keep each optimizer on its official package API. Introduce one task-sampling seam that accepts a candidate system prompt and a ground-truth-free problem, invokes an injected `AgentRuntime`, persists and reads back its trajectory, and returns only a clean final completion for scoring. Keep reflection on a small product-neutral message-model seam. Compose Reasoning, AIME evaluation, and endpoint construction in `alphaapollo.workflows` so Learning does not depend on a sibling product line.

**Runtime scope:** The production builder in this PR is intentionally single-turn, text-only, and no-tool (`_TextOnlyBridge`, `max_turns=1`). It establishes the auditable `AgentRuntime.run(AgentTask)` task-evaluation boundary. Multi-turn/tool-capable task execution is follow-up work; the fake tool-exchange test only verifies lossless result/trajectory serialization and is not evidence of production tool execution.

**Tech Stack:** Python, pytest, TextGrad, GEPA, SkillOpt, AlphaApollo Reasoning runtime and common trajectory interfaces.

---

### Task 1: Rebuild the PR branch on current main

**Files:**
- Verify: repository history and `origin/main`

1. Create an isolated worktree from current `origin/main`.
2. Replay only the six commits after `branch/learning/file_example` that belong to text optimization.
3. Resolve conflicts without importing unrelated learning-branch refactors.
4. Compare the resulting diff against the original PR diff.
5. Run the pre-change text-opt tests to establish the migrated baseline.

### Task 2: Add a runtime-backed task sampler

**Files:**
- Create: `alphaapollo/learning/text_opt/sampling.py`
- Create: `alphaapollo/workflows/text_opt.py`
- Modify: `alphaapollo/learning/text_opt/main_text_opt.py`
- Modify: `alphaapollo/learning/text_opt/optimizers/textgrad.py`
- Modify: `alphaapollo/learning/text_opt/optimizers/gepa.py`
- Modify: `alphaapollo/learning/text_opt/optimizers/skillopt.py`
- Test: `tests/workflows/test_text_opt.py`
- Test: optimizer unit tests under `tests/learning/text_opt/`

1. Write tests for a sampler returning a clean `AgentResult`, persisting a readable trajectory, and exposing usage and tool exchanges.
2. Write tests proving `truncated`, filtered, failed, `max_turns`, and contaminated results are not scored.
3. Add a Learning-owned `TaskSampler` protocol and a workflow-owned runtime-backed implementation.
4. Keep ground truth outside `AgentTask`; pass it only to the fitness function after the clean-result gate.
5. Adapt each optimizer evaluator to the shared sampler without changing the official optimizer algorithm.
6. Keep the reflection model on a lightweight message-model seam.

### Task 3: Harden configuration validation

**Files:**
- Modify: `alphaapollo/learning/text_opt/budget.py`
- Modify: `alphaapollo/learning/text_opt/main_text_opt.py`
- Test: `tests/learning/text_opt/test_budget.py`
- Test: `tests/learning/text_opt/test_main_text_opt.py`

1. Add failing tests for unknown budget keys, booleans, negative call limits, non-positive token limits, and non-finite or non-positive wall time.
2. Implement strict `Budget.from_config()` and value validation.
3. Add a failing entry-point test for `steps > 0` with an empty validation set.
4. Reject that configuration before constructing models or optimizers.

### Task 4: Make official backend tests mandatory

**Files:**
- Modify: `pyproject.toml`
- Modify: `tests/learning/text_opt/test_official_backends_smoke.py`

1. Ensure the declared test environment installs TextGrad, GEPA, and pinned SkillOpt.
2. Replace package-level skip behavior in required smoke tests with normal imports so missing official packages fail the gate.
3. Run each official backend smoke test independently.

### Task 5: Verify locally and on a real endpoint

**Files:**
- Verify only: no committed test outputs or endpoint secrets

1. Run all text-opt, session, reasoning, and trajectory tests.
2. Run the full unit suite, Ruff, Python compilation, and `git diff --check`.
3. Confirm the previous A100 endpoint configuration and dependencies still exist.
4. Run a bounded real-endpoint seed versus optimized evaluation for GEPA and SkillOpt, using five problems and recording only non-secret configuration and results.
5. Review the final `main...branch` diff and confirm it contains no unrelated parent-branch changes.

Real-endpoint reproduction configs and sanitized evidence records live under
`docs/evidence/text_opt/`. The configs intentionally contain no endpoint
credential; a local vLLM-compatible endpoint may use `EMPTY`.
