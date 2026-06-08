# AlphaApollo v3 — File Map & Role Report

> Migrated layout after the **verl-submodule migration** (milestone v1.0).
> Core principle: `verl` is an **unmodified pinned git submodule** (`third_party/verl` @ verl 0.9.0.dev);
> everything under `alphaapollo/` is the **downstream extension layer** that plugs into verl
> only through public seams (subclass / override / inject / register). Generated 2026-06-07.

---

## 1. Top-level layout

| Path | Role |
|------|------|
| `alphaapollo/` | The AlphaApollo extension package — all custom code (trainer, environments, rollout, rewards, tools, workflows). The only place edits happen. |
| `third_party/verl/` | **Pinned, read-only verl 0.9.0.dev submodule** (`.gitmodules` → github.com/verl-project/verl). Installed editable (`pip install -e third_party/verl --no-deps`). `import verl` resolves here. Never edited. |
| `examples/` | Launch scripts (notably `examples/rl/*.sh`) that invoke the entry points with Hydra overrides. |
| `ref/` | Migration research + the GPU-free PoC regression net (`tests/poc-scaffold/`, 35 tests). Not shipped; the safety net run after each `git submodule update`. |
| `tests/`, `scripts/`, `tools/` | Repo-level test harness scaffolding, helper scripts, and tooling. |
| `pyproject.toml` / `setup.py` / `installation.sh` / `requirements-verl.txt` | Packaging + the verl 0.9 dependency matrix (tensordict 0.10, vllm 0.8.5–0.12). `verl` is deliberately NOT a PyPI dep (prevents pulling the unrelated public package). |
| `VERSIONS.md` / `INSTALL.md` / `CLAUDE.md` / `README.md` | Version pin record, install steps, agent/project instructions, project overview. |
| `.planning/` | GSD planning artifacts (roadmap, phase plans, summaries, verification). Local-only (gitignored except `.md`). |
| `outputs/`, `wandb/` | Run outputs / experiment logs (gitignored). Checkpoints go to `/data1/xiao/checkpoints/` off the full `/home`. |

---

## 2. `alphaapollo/trainer/` — the migration heart (PPO/GRPO driver)

The thinnest possible layer over verl's `RayPPOTrainer`. This is where the "每step一行"
multi-turn RL is wired onto verl-native advantage/reward.

| File | Lines | Role |
|------|------|------|
| `trainer.py` | 422 | **`AlphaApolloRayPPOTrainer(RayPPOTrainer)`** — lean `fit()`: multi-turn rollout → `batch = gen_batch_output` (replaces verl's `batch.repeat(n).union`), `rm_scores` pre-bake, verl-native `compute_advantage`, episode metrics. Also the env-var-guarded baseline-capture hook + `_validate()` port. |
| `task_runner.py` | 103 | **`AlphaApolloTaskRunner`** — injection seam: builds `make_envs` + `TrajectoryCollector` + `AlphaApolloRayPPOTrainer` and hands them to verl's `run_ppo(task_runner_class=...)`. |
| `main_ppo.py` | 57 | Hydra entry point (`python -m alphaapollo.trainer.main_ppo`). Calls `run_ppo` with the AlphaApollo task runner. Entry for all RL `.sh` scripts. |
| `algos.py` | 62 | Reduced to `apply_invalid_action_penalty` only — advantage now uses verl-native `compute_advantage` (the fork's custom advantage was deleted). |
| `metrics.py` | 68 | `compute_episode_metrics(batch)` — episode/num_trajectories, tool_call_count, success_rate from `non_tensor_batch`. (Key-name compat fix landed in Phase 7.) |
| `main_sft.py` | 71 | Thin passthrough to verl-native `verl.trainer.sft_trainer.run_sft` + `MultiTurnSFTDataset` (Phase 6). |
| `main_generation.py` | 430 | Env-driven n-sample generation/eval extension (Phase 6). |
| `baseline_capture.py` | 166 | **(Phase 7)** `dump_baseline_step` — opt-in (`AA_BASELINE_DIR`) dump of per-step metrics.json + a schema batch_*.pt (response_mask/advantages/token_level_scores + traj_uid_count). |
| `drift_check.py` | 329 | **(Phase 7)** Pure-Python regression comparator: band (reward_mean/success_rate, abs+rel tolerance) + aggregate (traj/tool counts) + sanity floor; exits nonzero on drift. |
| `configs/*.yaml` | — | Hydra configs: `ppo_trainer_informal_math.yaml`, `ppo_trainer_smoke.yaml`, `sft_trainer_informal_math.yaml` (AlphaApollo custom fields live in the `alphaapollo.*` namespace). |
| `tests/` | — | `test_validate_port.py` (validate()/episode-metrics), `test_phase4_wiring.py` (injection seam). |

---

## 3. `alphaapollo/core/generation/` — rollout & inference (gray-area E)

| File | Role |
|------|------|
| `multi_turn_rollout/rollout_loop.py` | **`TrajectoryCollector.multi_turn_loop`** — the agent↔env loop producing the "每step一行" DataProto. Drives per-turn generation via `LLMServerClient.generate` (`AsyncTrajectoryMixin.generate_step`), assembles rows with `uid/traj_uid/rm_scores`, applies weight-sync lifecycle (update_weights before rollout / sleep after). |
| `multi_turn_rollout/utils.py` | Trajectory assembly helpers: `assemble_step_dataproto`, group filtering, success/tool_callings/traj_uid bookkeeping. |
| `api_generation.py` | CPU-only multi-turn inference against any OpenAI-compatible endpoint (no Ray/GPU). |
| `evolving/evolving_main.py`, `evolving_multi_models.py` | Self-evolution pipeline (policy + verifier over vLLM, no gradient updates). |

---

## 4. `alphaapollo/core/environments/` — vectorized env managers

The Gym-style RL environment layer. `make_envs()` (in `env_manager.py`) is the factory;
`base.py` defines `EnvironmentManagerBase` (reset/step/build_text_obs/success_evaluator).

| Path | Role |
|------|------|
| `base.py` | `EnvironmentManagerBase` abstract contract + `success_evaluator` (emits `success_rate` / `{data_source}_success_rate`). |
| `env_manager.py` | 5 concrete managers + `make_envs()` factory (dispatch by `env_name`). |
| `informal_math_training/` | Primary RL env (math, optional python_code tool). `env.py`/`core.py`/`envs.py`/`projection.py`/`base_text_env.py`. |
| `informal_math_evolving/` | Evolving-pipeline variant of the math env. |
| `cli_sandbox/` | CLI/code-execution env (wraps the Docker sandbox in `research/sandbox/`). |
| `terminalbench/`, `pinchbench/` | Benchmark envs (TerminalBench, PinchBench). |
| `memory/` | Conversation memory backends (`SimpleMemory`, evolving, N-dimensional). |
| `prompts/` | Per-environment system/observation prompt templates. |

Per env, the common file roles: `env.py` = manager glue, `core.py` = core logic,
`envs.py` = concrete env construction, `projection.py` = obs/action text projection,
`base_text_env.py` = text-env base.

---

## 5. Rewards

| Path | Role |
|------|------|
| `core/reward_manager/episode.py` | **`EpisodeRewardManager`** — registered via verl's `@register` + `AbstractRewardManager`; pure rule reward, `normalize_by_length` via reward_kwargs. The RL main-loop reward path (`rm_scores` pre-baked in rollout). |
| `reward_model/scalar_rm.py` | Standalone scalar reward model (detached Ray actor) — an **independent AlphaApollo extension**, no `BasePPORewardModel` inheritance. Used by the evolving pipeline, not the RL main loop. |

---

## 6. `alphaapollo/core/tools/` — executable agent tools

| File | Role |
|------|------|
| `core.py` | `@tool` decorator + `ToolGroup` registry (name→callable dispatch). |
| `manager.py` | `InformalMathToolGroup` — binds the tool set for the math env. |
| `python_code.py` | Sandboxed Python interpreter tool (timeout-guarded). |
| `informalmath_verify.py` | Math answer verification tool. |
| `agent.py` | Tool-calling agent helper. |
| `rag/` | DeepWiki RAG retrieval (`local_rag.py`, `rag_config.py`, `rag_utils.py`, `rag_test.py`). |

---

## 7. `alphaapollo/workflows/` — user-facing entry points

Thin CLI wrappers that load YAML, run data prep, and launch the trainer subprocess.

| File | Role |
|------|------|
| `rl.py` / `sft.py` / `test.py` / `evo.py` | `python -m alphaapollo.workflows.<x> --config <yaml>` entrypoints. |
| `api.py` | `rl()/sft()/test()/evo()` + `run_standard_workflow`/`run_trainer`/`run_modules` (config load, subprocess launch). |
| `common.py` | Shared workflow helpers. |

---

## 8. `alphaapollo/data_preprocess/` — dataset prep

| File | Role |
|------|------|
| `prepare_rl_training_data.py` / `prepare_rl_validation_data.py` | RL train/val parquet prep (MATH-lighteval / MATH-500). Import repointed to `verl.utils.reward_score.math_reward` in Phase 7. |
| `prepare_sft_no_tool.py` / `prepare_sft_tool.py` | SFT dataset prep. |
| `prepare_evolving_data.py`, `prepare_custom_data.py`, `prepare_merged_validation_data.py`, `prepare_informal_math_from_local.py`, `prepare_single_question.py` | Other dataset builders. |

---

## 9. Sandbox infra, context tooling & tests

The former research/ directory has been removed. Its contents now live in the proper layers:

| New Path | Role |
|----------|------|
| `alphaapollo/core/environments/sandbox/cli_sandbox_env.py` | Real-Docker sandbox: `CLISandboxEnv.execute(cmd)->EnvResult`, reset/close. Backs the `cli_sandbox` RL env. |
| `alphaapollo/core/environments/sandbox/base_env.py`, `agent.py` | Sandbox base env + CLI agent. |
| `alphaapollo/core/environments/sandbox/terminalbench_env.py`, `pinchbench_env.py` | Benchmark sandbox envs. |
| `alphaapollo/core/environments/sandbox/benchmarks/` | SWEBench, TerminalBench, PinchBench loaders. |
| `alphaapollo/core/tools/context/` | Context-window management utilities (`core.py`, `cli.py`, `adapters/`). |
| `tests/research/run_*.py`, `smoke_test.py`, `splits.py` | Dev runners, smoke test, dataset splits. |
| `tests/research/` | The CPU/Docker test suite — incl. Phase 7's `test_baseline_capture.py`, `test_drift_check.py`, `test_cli_sandbox_docker_smoke.py`, `test_checkpoint_warm_start.py`. |

---

## 10. `alphaapollo/core/__init__.py` & `alphaapollo/utils/`

| Path | Role |
|------|------|
| `core/__init__.py` | Declares NO module shim/monkey-patch — `import verl` resolves directly to the installed submodule (the migration's central guarantee). |
| `utils/ray_serve_llm.py` | Ray Serve LLM serving helper (used by evolving/inference). |

---

## Mental model (data flow)

```
examples/rl/*.sh
  └─ python -m alphaapollo.trainer.main_ppo   (Hydra entry)
       └─ run_ppo(task_runner_class=AlphaApolloTaskRunner)   [verl public seam]
            └─ AlphaApolloTaskRunner.run(): make_envs() + TrajectoryCollector + AlphaApolloRayPPOTrainer
                 └─ AlphaApolloRayPPOTrainer.fit():
                      multi_turn_loop(envs) ──► "每step一行" DataProto (rm_scores pre-baked)
                      ──► verl-native compute_advantage ──► update_actor
                      (DataProto is the universal container across all layers)
```

verl provides `RayPPOTrainer`, `compute_advantage`, `DataProto`, workers, checkpoint
manager — all unmodified. AlphaApollo subclasses/injects/registers around them.
