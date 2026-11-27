# Domains module map

Domain-specific environments, tools, runtimes, and verification adapters. Imports are lazy and do not start workflows, simulators, or optional providers.

| Domain | Modules | Documentation |
| --- | --- | --- |
| [bio/](bio/) | Chemistry, environment, STATE/evolution [runtime/](bio/runtime/), and [tools](bio/tools/README.md). | [Bio guide](../../docs/guides/bio/README.md), [eval setting](../../docs/domains/bio/eval_setting.md) |
| [math/](math/) | [answers/](math/answers/), [circle_packing/](math/circle_packing/), [search.py](math/search.py), [tools/](math/tools/), and [verification/](math/verification/). | [Math tools](../../docs/guides/reasoning/math-tools.md), [ALE](../../docs/domains/math/ale.md) |
| [robotics/](robotics/) | [Environment](robotics/environment/README.md), [execution.py](robotics/execution.py), [planning/](robotics/planning/), [policy/](robotics/policy/), [runtime/](robotics/runtime/), [skills/](robotics/skills/), and [tools/](robotics/tools/). | [Robotics docs](../../docs/domains/robotics/README.md), [eval setting](../../docs/domains/robotics/eval_setting.md) |
| [software/](software/) | [flashinfer.py](software/flashinfer.py) candidate feedback and [workspace.py](software/workspace.py) repair snapshots. | [Eval setting](../../docs/domains/software/eval_setting.md) |

Shared domain conventions live in [shared setting](../../docs/domains/shared_setting.md); workflow resource assembly lives in [workflows/](../workflows/README.md).
See [implementation ownership](../../docs/architecture/layout.md) for cross-package boundaries.
