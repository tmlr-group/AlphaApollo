# AlphaApollo prompts

Canonical model-facing templates and fixed instructions shared by Workflow,
domain renderers and dataset export.

## Layout

```text
alphaapollo/prompts/
├── config.py                 # PromptSpec validation, rendering and digests
├── resolver.py               # Packaged resources and stable public IDs
├── shared/                   # Model default and generic problem analysis
└── domains/
    ├── bio/                  # Ranking, agent-state and Mini_Cell instructions
    ├── math/                 # Verifier, solver variants and Circle Packing
    ├── robotics/             # Default toolset, prompt layers and VLA-first policy
    └── software/             # FlashInfer instructions and attributed templates
```

## Ownership

| Content | Owner | Reader |
| --- | --- | --- |
| Complete role templates | `shared/`, `domains/math/`, `domains/robotics/vla_first.yaml` | Workflow and dataset export |
| Instruction bundles and text templates | `domains/` | Domain renderers and example entry points |
| Tool schemas | `../tool_execution/tools/base.py` | `ToolCatalog` and Workflow composition |
| Dynamic observations, legal actions and task facts | Domain and Environment code | Environment adapters |
| Provider message conversion | `alphacore.generation` | Generation backends |
| Algorithm-only optimization prompts | Owning AlphaHebe algorithm | Owning algorithm |

Consumers own selection, dynamic data, orchestration, grants, termination,
visibility, rewards and retries. Runtime and Generation transport resolved
messages without adding prompt policy. Explicit experiment overrides remain
owned by their run recipe.

## Reading prompts

Resource paths define dotted references: `shared/model_default.yaml` is
`shared.model_default`, and `domains/math/bash/proposer.yaml` is
`domains.math.bash.proposer`. Published `roles.*` IDs remain stable aliases to
these same files, preserving existing configs, records and memory identities.
Resources are stored once; IDs are not repeated inside YAML files.

```python
from alphaapollo.prompts import resolve_prompt

prompt = resolve_prompt("shared.model_default")
messages = prompt.render_messages(problem="What is AlphaApollo?")
```

`resolve_prompt()` caches immutable `PromptSpec` records and rejects unknown
YAML keys. Required variables come from `{placeholders}`; rendering rejects
missing and unexpected variables. An empty `system` sends only a user message,
without promising that a model or provider supplies a default system instruction.

Domain bundles use `load_prompt_bundle(ref)`, which returns an independent
mapping for consumer-owned validation. Text templates use
`prompt_resource(ref, suffix=".txt").read_text(encoding="utf-8")`; `read_bytes()`
supports exact protocol hash checks. Hydra composition searches this package
after `alphaapollo.configs`, so configs select instructions without copying text.

Only packaged resources can be resolved. Custom inline prompts remain supported
by each consumer; arbitrary file paths and plugin search paths are outside the
resolver contract. A Workflow role uses either a complete `prompt_ref` or inline
`system_prompt`/`input_template`. Combining them, including a step-level input
override, is rejected. References own both system and user templates.

## Versions and digests

`version` is an author-maintained revision, not a historical version selector.
Changes to rendered `system`, `user_template`, `continuation_template` or
`visual_template`, including whitespace, require a version increment. Comments,
formatting outside scalar values and path-only moves do not. Historical
reproduction uses the Git commit containing the resource and its recorded digest.

`prompt_digest` covers rendered first-turn system/user text. It excludes tool
schemas, continuation/visual prompts, provider chat templates, model identity
and sampling parameters; it is not a complete request fingerprint. Domain
protocols retain their own version and exact-byte checks.

## Consumer variables

| Consumer | Available user-template variables |
| --- | --- |
| Workflow role templates | `branch_index`, `candidate`, `feedback`, `input_id`, `iteration`, `metadata`, `model`, `previous_output`, `problem`, `request_id`, `role`, `tools` |
| Dataset export with `prompt_ref` | `problem`, `statement` |

A resource whose placeholders exceed its consumer's variables is rejected.
Dataset export passes `task.public.prompt`, when present, as `{problem}`;
`{statement}` stays the raw public statement. It does not replace the template.
Contract tests render every packaged role with its consumer's variables.

## Tool schemas

Grant tools by ID and resolve their schemas through `ToolCatalog`. Workflow
passes them separately as `GenerationRequest.tools`; prompt resources do not
copy tool names, parameters or descriptions. Runtime receives the rendered
messages and granted schemas without rewriting them.
