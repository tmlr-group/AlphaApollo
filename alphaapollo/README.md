# AlphaApollo module map

| Owner | Responsibility |
| --- | --- |
| [execution.py](execution.py) | Public single-problem execution API (`execute_problem`, `EXECUTION_API_VERSION`). |
| [native_runtime.py](native_runtime.py) | Public native agent rollout API (`AlphaApolloAgentRuntime`, `NATIVE_RUNTIME_API_VERSION`). |
| [task_service/](task_service/README.md) | Durable tasks, conversations, approvals, workers, events, and workbench API v1. |
| [reasoning/](reasoning/README.md) | Native and external agent runtimes, model clients, search, and verification. |
| [workflows/](workflows/README.md) | Workflow configuration, composition, resource setup, memory, execution, and reporting. |
| [tool_execution/](tool_execution/README.md) | Tool grants, runtime sessions, episode workspaces, and environment bindings. |
| [domains/](domains/README.md) | Domain-specific environments, tools, and runtimes (`bio`, `math`, `robotics`, `software`). |
| [records/](records/README.md) | Messages, trajectories, artifacts, and workflow evidence records. |
| [integrations/](integrations/README.md) | Optional provider bindings for AlphaDiana and AlphaHebe. |
| [prompts/](prompts/README.md) | Shared prompt templates and domain prompt assets. |
| [configs/](configs/README.md) | Packaged Hydra defaults and domain configuration groups. |

Use [installation](../docs/INSTALL.md), [implementation ownership](../docs/architecture/layout.md), and [cross-repository interfaces](../docs/architecture/interfaces.md).
Domain imports are lazy; callers import each capability from its canonical owner above.
Historical Python pickles and implementation-bound continuation use their original frozen environment.
