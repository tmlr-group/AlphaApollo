# Task service module map

Durable task execution, conversation state, approvals, and the versioned workbench API consumed by Core GUI.

| Owner | Responsibility |
| --- | --- |
| [api.py](api.py) | Versioned `/api/v1` resource reads, mutations, and `WORKBENCH_API_VERSION`. |
| [service.py](service.py), [worker.py](worker.py) | Admitted task lifecycle, durable state, and child-process runner dispatch. |
| [conversations.py](conversations.py), [conversation_context.py](conversation_context.py) | Conversation indexes over canonical runs and opt-in context extraction. |
| [control.py](control.py), [capabilities.py](capabilities.py) | Task-bound stop/action decisions and operator-registered Python capabilities. |
| [python_evidence.py](python_evidence.py), [verification.py](verification.py) | Settled Python evidence reuse and task-owned assertion receipts. |
| [project_notes.py](project_notes.py) | Explicit project notes over Apollo's immutable memory contract. |
| [storage.py](storage.py), [progress.py](progress.py), [display_data.py](display_data.py) | Bounded evidence reads, delivery progress journal, and authorized display projections. |
| [recovery.py](recovery.py), [migrate.py](migrate.py), [setup_transition.py](setup_transition.py) | Worker leases, offline state copy, and explicit history relocation. |
| [model_binding.py](model_binding.py) | Opt-in lifecycle ownership for registered `llama.cpp` processes. |

Importing `alphaapollo.task_service` acquires no resources. HTTP serving, authentication, and UI assets stay in Core GUI; see [cross-repository interfaces](../../docs/architecture/interfaces.md#workbench-service) and the [workbench guide](../../docs/guides/environments/alpha-workbench.md).
