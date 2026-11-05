# Apollo implementation ownership

Apollo owns ordinary task execution. Core owns reusable execution, storage, memory,
model transport, and the independently installed interaction applications. Diana
owns prepared data and formal evaluation; Hebe owns improvement and training.

This layout completes the physical ownership map of issue #652. It does not rename
wire tool IDs, configuration keys, persisted records, or historical evidence.
Moving implementation files changes the installed runtime identity: historical
state must follow the existing explicit completed-history transition, never a
rewritten digest or automatic replay.

| Responsibility | Canonical implementation |
| --- | --- |
| Public task execution | `alphaapollo.execution`, `alphaapollo.native_runtime` |
| Tasks, conversations, approvals, events and recovery | `alphaapollo.task_service` |
| Agent loops and external agent adapters | `alphaapollo.reasoning.agents` |
| Model clients and Apollo generation policy | `alphaapollo.reasoning.agents.model` |
| Generic search, verification, selection | `alphaapollo.reasoning.search`, `verification`, `selection` |
| Workflow composition and resource binding | `alphaapollo.workflows.setup` |
| Scoped memory policy and workflow journal binding | `alphaapollo.workflows.memory` |
| Tool grants, sessions and environment bindings | `alphaapollo.tool_execution` |
| Math semantic tools, answer comparison and checks | `alphaapollo.domains.math` |
| Bio chemistry, scientific operations and state adapters | `alphaapollo.domains.bio` |
| Robot observations, planning, policy and semantic tools | `alphaapollo.domains.robotics` |
| User workspace repair and execution evidence | `alphaapollo.domains.software` |
| Messages, trajectories, artifacts and workflow records | `alphaapollo.records` |
| Optional data/evaluation and improvement bindings | `alphaapollo.integrations.diana`, `integrations.hebe` |
| Shared prompt templates and packaged defaults | `alphaapollo.prompts`, `alphaapollo.configs` |

Domain imports are lazy. Importing a domain does not start a workflow, simulator,
model, or optional provider. Domain workflow convenience functions call the public
workflow API; resource assembly stays under `workflows.setup`. Formal benchmark
adapters remain optional and retain their independent Diana authority.

`tool_execution` binds Apollo task grants, owned/borrowed sessions, application
records and output policy to Core mechanisms. Its sandbox, tool contract and
neutral transport facades delegate to Core; semantic scientific and robot tools
live with their domain. It is not a second generic execution framework.

## Compatibility and retirement

The machine-readable [module disposition map](../migrations/652-module-disposition.json)
records every moved file and retained import. `common`, `reasoning.runtime`,
`reasoning.robotics`, `workbench`, and `applications.optimization` are compatibility
surfaces only. New internal callers use canonical paths. Public module aliases
share the canonical object so registries, exception classes and monkeypatches do
not split into two implementations. Private workflow composition paths are retired.

The historical `learning`, `data_preprocess` and `evolving` import/command facades
retain only provider forwarding and declared legacy command argument adaptation.
They do not own training loops, dataset preparation, retrieval memory or search.
Their supported old commands and resource contracts are recorded separately; they
must not acquire new implementation. Internal application composition imports the
provider or its named integration directly.

Base schema export loads only Core/Apollo. Optional schema owners are selected
explicitly with `--integration diana` or `--integration hebe`. Canonical package
resources move with their implementations; rollback uses the preserved old wheel
combination and compatible state snapshot.

## Verification scope

Structural completion, installed compatibility and real runtime qualification are
separate claims. See the delivery record for exact candidate checks. Existing
server reports describe their historical wheel bytes. Deferred container, Codex,
training, ordinary Pi and Hebe numeric profiles are not made passing by this move.
