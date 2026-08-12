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

The generic orchestrator is now `alphaapollo.workflows.Workflow`, interpreted by
`WorkflowExecutor` from strict configuration and reusable presets. `SingleBranchLoop`
remains an evaluation/certification compatibility path until its session and durable
witness consumers migrate; it is no longer the public Workflow abstraction.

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
- **Adapt:** keep topology in the configuration-driven `Workflow` / `WorkflowExecutor`
  seam. `loopUntilDry`'s bounded-progress idea can inform explicit transition budgets;
  best-of-N and multi-branch forms are configurations, not new engine classes.
- **Acceptance:** generic executor tests cover branching, bounded loops, ensembles,
  verifier routing, and result selection without a workflow-specific Python class.

## Repos to read (local mirrors under ~/project/knowledge and the plan's reference list)
Claude Code · Codex · opencode · Hermes agent (TUI/memory for the trajectory viewer)
· pi (`earendil-works/pi`, pi-dynamic-workflows, pi-flows).
