# Ownership and Review

Do not infer a person's ownership from a directory name. `OPEN` is deliberate.

| Area | Implementation owner | Blocking reviewers | State |
|---|---|---|---|
| target tree and dependency rules | Architecture Group | Jinbo, Weikai, Chentao | proposed |
| Common Environment | Jinbo / Group 0 | Architecture reviewers | active |
| Common API generation | Jinbo / Group 0 | Architecture + Reasoning consumer | active |
| vLLM/SGLang rollout and DataProto | Learning group | Learning owner + Architecture boundary review | planned |
| execution/tools | OPEN | Architecture + assigned owner | blocked |
| sandbox/workspace | OPEN | Architecture + assigned owner | blocked |
| trajectory persistence | OPEN | Architecture + assigned owner | blocked |
| Reasoning policy/interfaces | Reasoning group | Reasoning owner + Architecture boundary review | planned |
| Evolving policy | Evolving group | Evolving owner + Architecture boundary review | planned |

Claude Code review is advisory. It cannot replace a human owner or blocking
reviewer and cannot authorize push/PR/merge.
