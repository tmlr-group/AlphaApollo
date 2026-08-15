# AlphaApollo prompts

`alphaapollo.common.prompts` is the canonical source for model-facing prompts
shared by Learning, Reasoning, Workflow composition, and dataset export.

## Ownership

| Content | Canonical location | Reader |
| --- | --- | --- |
| Role system and user prompts | `resources/roles/` | Workflow and dataset export |
| Environment interaction protocols | `resources/environments/` | Learning and Reasoning adapters |
| Native tool schemas | `../execution/tools/base.py` | `ToolCatalog` and Workflow composition |
| Dynamic observations and legal actions | `../environment/` | Environment adapters |
| Provider message conversion | `../generation/` | Generation backends |
| Algorithm-only optimization prompts | owning package under `learning/` | owning algorithm |

Shared prompt resources are data and rendering contracts. Consumers still own
prompt selection, orchestration, termination, visibility, reward, and retry
policy. Runtime and Generation code transport resolved messages without adding
prompt policy.

## Reading prompts

Resource paths define their stable references: for example,
`resources/environments/search.yaml` is `environments.search`. IDs are not
repeated inside YAML files.

```python
from alphaapollo.common.prompts import resolve_prompt

prompt = resolve_prompt("environments.search")
initial = prompt.render_user(task_description="What is AlphaApollo?")
```

`resolve_prompt()` caches immutable `PromptSpec` records, rejects unknown YAML
keys, and derives each template's required variables from its `{placeholders}`.
Rendering rejects missing and unexpected variables.

An empty `system` means no system message. Use `roles.model_default` when the
model should receive only the rendered user message and its own provider chat
template should supply any model-native defaults.

## Tool schemas

Tool schemas are execution contracts, not duplicated prompt text. Grant tools
by ID and resolve their schemas from the canonical catalog:

```python
from alphaapollo.common.execution.tools import ToolCatalog

schema = ToolCatalog().get("bash").to_openai_tool()
```

Workflow composition reads role tool IDs, resolves them through `ToolCatalog`,
and passes the schemas as `GenerationRequest.tools`. Prompt resources never
copy tool names, parameters, or descriptions.

## Composition

1. A Workflow or Learning configuration selects a `prompt_ref`.
2. `resolve_prompt()` validates and loads the packaged resource.
3. The consumer renders task or environment variables.
4. Workflow resolves granted tools separately through `ToolCatalog`.
5. Runtime receives resolved messages and tool schemas without rewriting them.
6. Dataset exports record the rendered prompt digest and, when used, the prompt
   reference and version.

Inline Workflow prompts remain supported for compatibility. A role must use
either `prompt_ref` or inline `system_prompt`/`input_template`; combining them
is rejected instead of relying on implicit precedence or string merging.
