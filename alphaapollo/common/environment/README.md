# Common Environment

`alphaapollo.common.environment` owns the policy-free interaction between one
model trajectory and one task environment.

```text
Reasoning rollout producer / AgentRuntime
  -> RuntimeEnvironmentAdapter (current MVP seam)
  -> BaseEnvironment
       -> DefaultEnvironment
       -> AlfWorldEnvironment
       -> SearchEnvironment
       -> SokobanEnvironment
       -> WebShopEnvironment
  -> EnvironmentTransition
  -> Learning consumer (reward / credit / advantage / update)
```

## Public contract

- `EnvironmentContext` carries resolved episode identity, prompts, seed, task
  payload, environment config, and reproducibility metadata.
- `EnvironmentInitResult` returns the first observation and public metadata.
- `EnvironmentTransition` returns observation, raw task reward, `done`, terminal
  success, response-format validity, environment-action validity, termination
  reason, and task metadata.
- `BaseEnvironment` defines `init`, `step`, `terminate`, and idempotent `close`.
- `RuntimeEnvironmentAdapter` only translates the current MVP Runtime's
  `init(system, prompt)` surface. It does not decide whether an action ends a task.

A terminal transition must have a termination reason. `success` is reported only
on terminal transitions. Combined legacy action validity is the conjunction of
response-format and environment-action validity.

The package intentionally owns no batching, model decoding, prompt sampling,
credit assignment, advantage calculation, optimizer update, evaluator ground
truth, or experiment scheduler.

## Layout

```text
environment/
├── base.py
├── types.py
├── registry.py
├── runtime_adapter.py
├── default/
│   ├── environment.py
│   └── tool_bridge.py
├── alfworld/
├── search/
├── sokoban/
└── webshop/
```

The environment registry is lazy so importing the common package does not load
optional benchmark dependencies. Concrete backends are injected into the
single-episode wrappers and remain independently testable.

## Temporary Learning compatibility

Until #174 provides a task-agnostic concurrent rollout producer, the existing
Learning collector still consumes vector managers. That code is isolated under
`alphaapollo.learning.on_policy.rollout.temporary_environment_*` and marked with:

```text
TEMPORARY COMPATIBILITY
TODO(#174): remove when Learning consumes RolloutBatch and no longer calls
envs.reset()/envs.step().
```

It is not exported as common Environment API.

## Default tool environment

`DefaultEnvironment` retains the governed tool path:

```text
DefaultEnvironment
  -> injected GatewayToolBridge
  -> resolved ToolGateway
  -> ExecutionRuntime / sandbox
```

It owns episode lifecycle, tool observations, event capture, trajectory read-back,
and workspace-lease cleanup. Tool/catalog/sandbox policy remains resolved by the
composition root before the Environment is constructed.
