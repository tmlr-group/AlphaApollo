# Integrations module map

Optional provider composition for AlphaDiana and AlphaHebe. Importing `alphaapollo.integrations` loads no optional provider.

| Provider | Start here | Responsibility |
| --- | --- | --- |
| AlphaDiana | [diana/schemas.py](diana/schemas.py) | Diana-dependent schema owners loaded only under explicit `--integration diana` export. |
| AlphaHebe optimization | [hebe/README.md](hebe/README.md) | Prompt and workflow [adapters/](hebe/adapters/), [config.py](hebe/config.py), [generation_sampling.py](hebe/generation_sampling.py), and [main.py](hebe/main.py). |
| AlphaHebe training export | [hebe/training_export.py](hebe/training_export.py) | Explicit, content-bound offline SFT projection of Apollo text trajectories. |

Diana owns prepared data and formal scoring; Hebe owns optimization runs and training execution.
See [cross-repository interfaces](../../docs/architecture/interfaces.md#optional-diana-and-hebe-providers), [Hebe composition](../../docs/guides/integrations/hebe/architecture.md), [trajectory-to-sft](../../docs/guides/integrations/hebe/trajectory-to-sft.md), and [integration examples](../../examples/integrations/README.md).
