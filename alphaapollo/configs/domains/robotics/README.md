# Robotics configuration

This directory owns the packaged Robotics recipes. Concrete experiments remain
under [`examples/robotics/configs/runs/`](../../../../examples/robotics/configs/runs/).
Shared Agent runtimes, datasets, and cross-domain presets live under
[`../../shared/`](../../shared/).

| Resource | Responsibility |
| --- | --- |
| `evaluation.yaml` | Compose the evaluation root and declare the execution mode, scoring, and required run inputs. |
| `profiles/` | Define benchmark protocols (`robodojo/`; the development branch also carries LIBERO, LIBERO-Pro, RoboCasa, and VLABench profiles): seeds, resets, camera shape, rollout counts, horizons, and success metrics. Reserved profile IDs are validated against these packaged resources. |
| `deployment/openpi/` | Launch a managed OpenPI service or connect to an operator-owned service (`robodojo_native`, `robodojo_shared`, `local`, `remote`, plus benchmark-specific external deployments on the development branch); declare endpoints, checkpoint identity, and timeouts. |
| `environment/` | Select the simulator backend (`robodojo`; the development branch also carries `libero`, `robocasa`, and `vlabench`) and artifact storage. Benchmark protocol values come from the profile. |
| `preset/` | Define explicit multi-stage Robotics Workflow roles, prompts, stages, and transitions (`plan_execute_review`, `plan_execute_self_revise`). |

A run selects these resources independently. The Agent runtime controls the
language-model loop; the OpenPI deployment supplies the robot action policy.
All Agent runs use the shared Workflow executor. With `workflow: null`, the
composer builds one Agent node from the driver's runtime and prompt options;
selecting `preset/` replaces that shorthand with an explicit graph. Direct VLA
runs use the policy without an Agent runtime or Workflow.

```yaml
defaults:
  - domains/robotics/evaluation
  - domains/robotics/deployment/openpi@deployment: robodojo_native
  - /shared/runtime@runtimes.robot_agent: alphaapollo
  - domains/robotics/environment@environment: robodojo
  - override /domains/robotics/profiles@evaluation_profile: robodojo/panel60_v1
  - _self_
```

This is a composition fragment, not a complete run. The run must still supply
the dataset, driver, scope, run ID, output directory, and operator inputs;
[`robodojo_pi05_agentic.yaml`](../../../../examples/robotics/configs/runs/robodojo_pi05_agentic.yaml)
is a complete run built this way. Always select a profile with `override`: the
root's default profile belongs to a benchmark that RoboDojo releases do not ship.

`evaluation.yaml` uses Hydra's `_global_` package and absolute group references.
Moving resources under `domains/robotics/` does not add a `robotics` key to the resolved
RunConfig: the fields remain `evaluation_profile`, `deployment`, `environment`,
`workflow`, and `runtimes`. The example above replaces the root's empty
`environment: none` resource with the selected Robotics environment.

## Diagnostic recovery presets

| Preset | Shared-episode loop |
| --- | --- |
| `plan_execute_review` | Execute → independent diagnosis → revise → execute. |
| `plan_execute_self_revise` | Execute → self-revise → execute, without an independent verifier. |

The paired presets use identical actor prompts and grants. Only the executor has
`control_arm`, `vla_act`, and `finish`; the planner and reviser cannot actuate.
The reviser supplies concrete correction arguments and expected observations,
and the executor checks the resulting observations before continuing the original
VLA instruction. Keep runtime-level `tools: []`, because runtime grants are added
to every role using that runtime.

These presets no longer route a model `pass` to an early stop. Both continue
until the environment terminates or a configured hard limit is reached.
`finish` ends one executor stage. The graph allows 100 revision transitions;
the paired examples use a total Environment-turn limit of 200 so stalled runs
reach an auditable method budget before the graph fallback. A method limit is
not physical budget exhaustion or benchmark success.

When comparing the paired presets, keep physical budgets, datasets, and
prompt-policy limits matched across both arms and inspect the persisted stage
and action evidence. The paired examples are LIBERO recipes on the development
branch (`libero_openpi_pi05_workflow.yaml` and `libero_openpi_pi05_self_revise.yaml`);
no RoboDojo recipe selects a preset yet. A recipe that selects one with
`domains/robotics/preset@workflow: <preset>` must not set `driver.options.runtime`
or `driver.options.system_prompt`, because the Workflow roles own them.

## Migrating existing defaults lists

The old resource paths are removed. Update downstream Hydra references as
follows; resolved field names, profile IDs, values, and CLI flags are unchanged.

| Previous selection | Current selection |
| --- | --- |
| `robotics_evaluation` | `domains/robotics/evaluation` |
| `deployment/openpi@deployment: local` | `domains/robotics/deployment/openpi@deployment: local` |
| `override environment: robotics/libero` | `domains/robotics/environment@environment: libero` |
| `preset@workflow: robotics/plan_execute_review` | `domains/robotics/preset@workflow: plan_execute_review` |
| `override /evaluation_profile@evaluation_profile: robotics/robocasa/robocasa365_v1` | `override /domains/robotics/profiles@evaluation_profile: robocasa/robocasa365_v1` |

The same group changes apply to the `remote` and `robocasa365_external`
deployments, the `robocasa` environment, and the other profiles. A standalone
profile selection is now `domains/robotics/profiles@evaluation_profile: <resource>`.
Overrides of an already selected deployment use
`override domains/robotics/deployment/openpi@deployment: remote`.

The environment selection no longer uses `override`: it selects a different
group into the existing `environment` field, after the root's empty default.
Benchmark settings still belong exclusively to `evaluation_profile`; changing
the directory layout does not relax profile ownership or reserved-ID checks.
