# Apollo implementation ownership

Apollo owns ordinary task execution. Core owns reusable execution, storage, memory,
model transport, and the independently installed interaction applications. Diana
owns prepared data and formal evaluation; Hebe owns improvement and training.

This layout defines the physical ownership map. It does not rename wire tool
IDs, configuration keys or persisted records.

| Responsibility | Canonical implementation |
| --- | --- |
| Public task execution | `alphaapollo.execution`, `alphaapollo.native_runtime` |
| Task admission, approvals, progress and recovery | `alphaapollo.task_service.tasks` |
| Conversation history, context and project notes | `alphaapollo.task_service.conversations` |
| Registered local model resources and process lifecycle | `alphaapollo.task_service.models` |
| Agent loops and external agent adapters | `alphaapollo.reasoning.agents` |
| Model clients and Apollo generation policy | `alphaapollo.reasoning.agents.model` |
| Generic search and verification | `alphaapollo.reasoning.search`, `alphaapollo.reasoning.verification` |
| Workflow output selection and voting | `alphaapollo.workflows.selection` |
| Workflow composition and resource binding | `alphaapollo.workflows.setup` |
| Scoped memory policy and workflow journal binding | `alphaapollo.workflows.memory` |
| Tool grants, sessions and environment bindings | `alphaapollo.tool_execution` |
| Math semantic tools, answer comparison and checks | `alphaapollo.domains.math` |
| Bio chemistry, scientific operations and state adapters | `alphaapollo.domains.bio` |
| Robot observations, planning, policy and semantic tools | `alphaapollo.domains.robotics` |
| User workspace repair and execution evidence | `alphaapollo.domains.software` |
| Agent interaction records | `alphaapollo.records.trajectory` |
| Workflow steps, checkpoints and run summaries | `alphaapollo.records.workflow` |
| Optional data/evaluation and improvement bindings | `alphaapollo.integrations.diana`, `integrations.hebe` |
| Shared prompt templates and packaged defaults | `alphaapollo.prompts`, `alphaapollo.configs` |

Domain imports are lazy. Importing a domain does not start a workflow, simulator,
model, or optional provider. Domain workflow convenience functions call the public
workflow API; resource assembly stays under `workflows.setup`. Formal benchmark
adapters remain optional and retain their independent Diana authority.

`tool_execution` binds Apollo task grants, owned/borrowed sessions, application
records and output policy to Core mechanisms. Generic sandbox, tool contracts and
neutral transport are imported directly from Core; semantic scientific and robot tools
live with their domain. It is not a second generic execution framework.

## Canonical-only boundary

AlphaApollo removes the legacy `common`, `evolving`, `learning`, `data_preprocess`,
`workbench`, `applications`, `reasoning.runtime`, and `reasoning.robotics` trees
of earlier AlphaApollo versions.

Current callers import the implementation owner directly. Core owns generic
execution and model transport; Diana owns dataset preparation and formal scoring;
Hebe owns improvement and training. Apollo integration modules contain only real
Apollo composition and policy. Redundant forwarding modules are removed, including
nested legacy aliases. Public package exports may expose their owned contracts;
they do not recreate removed namespaces or mutate `sys.modules`.

This is a breaking Python and CLI change. Pickles naming removed modules cannot
be loaded by this version; use the earlier version to read artifacts that
reference them. Stable wire schemas and scientific inputs retain their existing
versions.

Base schema export loads only Core/Apollo resources from their canonical owners.
Diana's optional schema owners require explicit `--integration diana`.
Install compatible AlphaCore, AlphaDiana and AlphaHebe versions as described in
[INSTALL.md](../INSTALL.md); do not combine this release with old 0.1 provider
applications.
