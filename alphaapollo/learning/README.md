# Learning runtime

Owner: Learning group. This package owns the optional verl-facing training
runtime while preserving the dependency direction `learning -> common -> schema`.

- `adapters/` restores durable Common inference manifests into verl `DataProto`.
- `common.environment.provider` owns reusable benchmark resources and vends one
  `BaseEnvironment` per trajectory; `on_policy/environment_providers.py` sizes
  the train/validation providers from Learning config; Reasoning owns batching
  and scheduling.
- `on_policy/` contains the multi-turn rollout, episode reward attribution, trainer
  extension hooks, and algorithm plugin boundary.
- `off_policy/` contains the verl SFT entry and preference-optimization extension seam.
- `text_opt/` and `export/` reserve owner-local extension points.

The migrated runtime comes from `branch/learning/file_example` at
`1eaa9d1fdd38bc0edba40673bff5b2fa33ebc92f`; the rollout and episode reward source
was the same branch's former `alphaapollo/core/generation/multi_turn_rollout/` and
`alphaapollo/core/reward_manager/`. Those capabilities now live wholly inside
Learning. Algorithm implementations are deliberately excluded from this shared
base and land in their own PRs.

Generation no longer owns rollout capture. The on-policy collector therefore
returns its live `DataProto` directly; durable training capture is deferred to a
separate Learning-owned boundary. `DataProtoAdapter` continues to restore
existing schema-valid `InferenceCaptureRecord` archives without requiring the
retired Common recorder API.
