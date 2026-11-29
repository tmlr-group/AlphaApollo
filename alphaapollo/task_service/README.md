# Task service module map

Durable task execution, conversation state, approvals, and the versioned workbench API consumed by Core GUI.

| Owner | Responsibility |
| --- | --- |
| [api.py](api.py) | Versioned `/api/v1` resource reads, mutations, and `WORKBENCH_API_VERSION`. |
| [service.py](service.py) | Shared service owner and composition of task, conversation, and model operations. |
| [tasks/](tasks/) | Task admission, workers, progress, approvals, recovery, verification, and task resources. |
| [conversations/](conversations/) | Conversation indexes, inputs, canonical history reuse, context, project notes, and explicit setup transitions. |
| [models/](models/) | Registered local models, process lifecycle, observations, token counting, and model resources. |
| [storage.py](storage.py), [display_data.py](display_data.py), [errors.py](errors.py) | Shared bounded I/O, display formatting, and request errors. |
| [migrate.py](migrate.py) | Public offline state-copy command. |

Importing `alphaapollo.task_service` acquires no resources. HTTP serving, authentication, and UI assets stay in Core GUI; see [cross-repository interfaces](../../docs/architecture/interfaces.md#workbench-service) and the [workbench guide](../../docs/guides/environments/alpha-workbench.md).
