# Deferred Work

The Group 0 foundation does not implement:

- vLLM/SGLang rollout or service lifecycle;
- verl worker, DataProto, tensor batches;
- reward, advantage, actor/critic, trainer;
- concrete Tool/Sandbox/Workspace migrations;
- TrajectoryStore relocation;
- Solver/Verifier/revise/stop policy;
- evolving memory, skills, or multi-agent policy;
- scheduler, branch, global budget, checkpoint, UI;
- universal registry;
- restoration of any legacy entry point or compatibility shim.

Deferral preserves ownership. It does not mean these capabilities are removed
from the product roadmap.

The clean branch intentionally contains none of the deferred implementations.
Owners port them from `origin/main`, v2 `cb17ca2`, Phase 03–05 `5fe306d`, or a
newer approved source branch.
