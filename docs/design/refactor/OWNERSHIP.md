# Ownership and Review

Do not infer a person's ownership from a directory name. `OPEN` is deliberate.

| Area | Implementation owner | Blocking reviewers | State |
|---|---|---|---|
| target tree and dependency rules | Architecture Group | Jinbo, Weikai, Chentao | proposed |
| Common Environment | Jinbo / Group 0 | Architecture reviewers | active |
| Common API generation | Jinbo / Group 0 | Architecture + Reasoning consumer | active |
| inference capture manifest/mechanism | Jinbo / Group 0 draft | Learning + Architecture | implemented; review pending |
| Common ArtifactStore | Jinbo / Group 0 | Tool/Trajectory consumers + Architecture | implemented; review pending |
| Common Trajectory persistence | Jinbo / Group 0 | Reasoning/Learning consumers + Architecture | implemented; review pending |
| vLLM/SGLang rollout and DataProto runtime | Learning group | Learning owner + Architecture boundary review | initial restore adapter only; rollout planned |
| execution/tools | OPEN (Issue #100 candidates: Weikai/Jiaxuan) | Architecture + assigned owner | blocked |
| sandbox/workspace | OPEN (Issue #100 candidates: Ruiqiu/Yiming) | Architecture + assigned owner | blocked |
| persistent Schema contracts | Jinbo / Group 0 draft; contract-specific semantic owners | Architecture + every affected consumer | minimum implemented; freeze review pending |
| Reasoning policy/interfaces | Reasoning group | Reasoning owner + Architecture boundary review | planned |
| Evolving policy | Evolving group | Evolving owner + Architecture boundary review | planned |

Claude Code review is advisory. It cannot replace a human owner or blocking
reviewer and cannot authorize push/PR/merge.
