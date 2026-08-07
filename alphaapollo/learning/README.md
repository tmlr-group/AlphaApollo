# Learning runtime

Owner: Learning group. This package owns the optional verl-facing training
runtime while preserving the dependency direction `learning -> common -> schema`.

- `adapters/` restores durable Common inference manifests into verl `DataProto`.
- `environments/` provides Learning-owned benchmark managers over Common's `Env` seam.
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

Every rollout step stores a safe inference manifest through Common's
`InferenceRecorder`; the resulting artifact reference travels with the runtime
batch. Pickled `DataProto` objects are not the durable record.
