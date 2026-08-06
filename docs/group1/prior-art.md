# Prior art — what Group 1 borrows from advanced agents, and what it does not

The point of this note: when you implement your slice, study the right existing
agent's mechanism and adapt it, instead of inventing from scratch or copying a whole
framework. This is a reference for implementation, not part of the core design.

## Principle

Borrow **mechanisms** (agent loop, tool calling, sandboxed execution, context
management, workflow primitives). Do **not** borrow **philosophy** — these agents
optimize for autonomous task completion and trust the model's own judgment
("looks done"). Our value is the opposite: a controlled loop whose certification
is deterministic (FP=0) and whose ground truth is isolated. The solver and the
orchestrator are places where we are "just another agent" and should borrow freely;
the verifier's certification layer is original and is never borrowed.

## What is already done here

The orchestrator is now a pluggable seam: `reasoning/workflow.py` defines
`ReasoningWorkflow`, and `SingleBranchLoop` is its first implementation. "The loop
is one workflow form" is realized — a best-of-N or multi-branch form is a new class
implementing `run`, with no change to the loop core, the Solver/Verifier protocols,
or the schema. Those other forms stay deferred while Branch = 1.

## Per-slice study list (study -> adapt -> acceptance)

### Solver (Yiming)
- **Study:** Claude Code / Codex agent loop (turn-based tool-call loop, context
  compaction, sub-agent/Task spawning); opencode's provider-agnostic session/model
  routing. pi-dynamic-workflows' `pipeline()` for staged refinement.
- **Adapt:** a multi-turn ReAct solver behind the frozen `Solver` protocol
  (`propose`/`revise`). Only the final tool-free output is the candidate. Tool use
  waits on the Group 2 sandbox; do the no-tool multi-turn version first.
- **Acceptance:** the solver runs end-to-end against the Qwen3.5-27B API — proposes
  a candidate, revises on the returned `VerificationReport`, and produces a final
  answer; a real problem is solved (already observed on AIME Problem 60). Multi-turn
  must not regress the single-shot solve on a fixed problem set.

### Verifier (Shiyang)
- **Study:** Codex's sandboxed execution model (approval / sandbox levels) for
  independent recompute in isolation; pi's `verify()` (N reviewers vote) and
  `judgePanel()` (N judges score) for the multi-vote structure.
- **Adapt (two layers, keep them separate):**
  - *Certifying layer* — deterministic recompute / proof check produces the witness.
    This is the only thing that can set `fp_risk = 0` and certify. Original to us.
  - *Triage layer* — the LLM multi-vote (pi's `verify`/`judgePanel` shape) produces
    a verdict and feedback but is trust-capped and **never** certifies.
- **Do NOT borrow:** "self-consistency / self-critique / majority vote passed →
  therefore correct". An LLM agreeing with itself is not a witness. Certification
  stays deterministic.
- **Acceptance:** on recorded candidates, PASS+witness on known-correct, FAIL on
  known-wrong, certifies only with a deterministic witness, FP=0 held; injection in
  the candidate cannot flip the verdict.

### Orchestrator / workflow + guardrails (Jinbo)
- **Study:** pi-dynamic-workflows primitives (`agent`/`parallel`/`pipeline`/
  `loopUntilDry`/`judgePanel`) as the vocabulary for future workflow forms;
  Claude Code hooks as a model for an enforced guardrail (our FP=0 gate is exactly
  a hard guardrail on the certify path); pi's deterministic-replay discipline
  (no nondeterminism in the orchestrator, position-keyed events, journal resume) as
  validation of our trajectory replay.
- **Adapt:** keep `ReasoningWorkflow` as the seam (done). `loopUntilDry`'s "stop
  after K rounds with no new progress" can inform the termination policy instead of
  a bare `max_rounds`. Deferred forms (best-of-N via `judgePanel`, multi-branch via
  `parallel`) are additive new implementations, not core changes.
- **Acceptance:** the interface exists, `SingleBranchLoop` conforms, and an alternate
  workflow plugs into the same `run` seam without touching the loop core (see
  `tests/reasoning/test_workflow.py`).

## Repos to read (local mirrors under ~/project/knowledge and the plan's reference list)
Claude Code · Codex · opencode · Hermes agent (TUI/memory for the trajectory viewer)
· pi (`earendil-works/pi`, pi-dynamic-workflows, pi-flows).
