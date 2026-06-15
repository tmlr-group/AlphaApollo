# Virtual Cell Migration Audit Log

Date: 2026-06-08

## Scope

This audit checks the current migration status of the v2 virtual-cell logic into v3-dev.

- v2 source baseline: `/data_4T_3/rqwang/AlphaApollo`
- v3-dev migration target: `/data_4T_3/rqwang/AlphaApollo-v3-dev`
- IDE-open repository also checked: `/data_4T_3/rqwang/AlphaApollo_0`

In code, "virtual cells" maps to `perturbation_prediction_evolving`.

## Plan Executed

1. Confirm repository targets, branches, and dirty worktree boundaries.
2. Compare v2/v3-dev/AlphaApollo_0 file-level migration coverage for perturbation prediction.
3. Inspect interface continuity across prompts, env manager, memory, dataset loader, evolving main loop, configs, and scripts.
4. Run lightweight usability checks where possible, without launching models or loading large datasets.
5. Save this log with completed checks, missing work, and validation limitations.

## Repository State Observed

`AlphaApollo` v2:

- Branch: `main...origin/main [ahead 4]`
- Modified: `README.md`, `alphaapollo/core/environments/env_manager.py`

`AlphaApollo-v3-dev`:

- Branch: `healthcare-xiao...origin/healthcare-xiao`
- Modified: `alphaapollo/core/environments/env_manager.py`
- Modified: `alphaapollo/core/generation/evolving/evolving_main.py`
- Modified: `alphaapollo/core/generation/evolving/utils/dataset_loader.py`
- Untracked: `alphaapollo/core/environments/perturbation_prediction_evolving/`
- Untracked: `examples/configs/vllm_perturbation_prediction.yaml`

`AlphaApollo_0`:

- Branch: `main...origin/main [behind 3]`
- Contains circle-packing related work.
- No `perturbation_prediction_evolving`, `ScoreRoundMemory`, or perturbation prompt migration was found.

## Successfully Migrated Into v3-dev

The following pieces are present in `AlphaApollo-v3-dev`:

- `alphaapollo/core/environments/perturbation_prediction_evolving/`
- `env.py`
- `envs.py`
- `projection.py`
- `utils/checker.py`
- `utils/tools.py`
- `utils/__init__.py`
- `PerturbationPredictionEvolvingEnvironmentManager` in `alphaapollo/core/environments/env_manager.py`
- staged action policy scaffolding in the perturbation env manager
- candidate extraction from checker results
- checker-forcing logic for stage 2 candidate runs
- policy/verifier prompt call sites in the env manager
- `load_perturbation_prediction_data()` in `alphaapollo/core/generation/evolving/utils/dataset_loader.py`
- `perturbation_prediction_evolving` branch in `evolving_main.py` env construction
- perturbation candidate selection helpers in `evolving_main.py`
- perturbation memory observation/action helper functions in `evolving_main.py`
- config file `examples/configs/vllm_perturbation_prediction.yaml`

## Not Yet Migrated / Incomplete

The following v2 pieces are missing or incomplete in `AlphaApollo-v3-dev`:

- Missing prompt module:
  `alphaapollo/core/environments/prompts/perturbation_prediction_evolving.py`
- Missing `get_prompt_module(env_name)` dispatch in v3-dev `evolving_main.py`.
- v3-dev `evolving_main.py` still imports and uses informal-math prompt constants directly.
- Missing `ScoreRoundMemory` implementation and export in v3-dev memory package.
- v3-dev still constructs `solution_memory = NDimensionalMemory(...)` for all envs.
- Missing v2 perturbation data preprocessing script:
  `alphaapollo/data_preprocess/prepare_perturbation_prediction.py`
- Missing v2 perturbation run scripts:
  `examples/evo/run_evo_perturbation_prediction.sh`
  `scripts/run_perturbation_prediction.sh`
- Missing v2 perturbation visualization scripts:
  `scripts/plot_perturbation_prediction_evolution.py`
  `scripts/visualize_perturbation_run.py`
- Missing v2 config variants:
  `vllm_perturbation_prediction_debug20.yaml`
  `vllm_perturbation_prediction_debug50.yaml`
  `vllm_perturbation_prediction_full20.yaml`
  `vllm_perturbation_prediction_full50.yaml`
- `AlphaApollo_0` has no virtual-cell migration content currently.

## Interface Findings

### Prompt Interface

v2 has `get_prompt_module(env_name)`:

- `circle_packing_evolving` -> circle prompts
- `perturbation_prediction_evolving` -> perturbation prompts
- default -> informal math prompts

v3-dev does not have this dispatch. It still imports prompt constants from `informal_math_evolving` at module scope and uses them in:

- verifier aggregation
- verifier repeat sampling
- policy repeat sampling fallback
- summarization

This means perturbation execution can still use math-specific prompts even where a perturbation-specific template is required.

### Lightweight Verifier Interface

v2 `PERTURBATION_EVOLUTION_VERIFIER_TEMPLATE` expects:

- `method_summary`
- `checker_metrics`

v3-dev currently calls it with:

- `question`
- `method_summary`
- `stderr_summary`

This is an interface mismatch. If the prompt module is added unchanged from v2, this path will raise a format error for missing `checker_metrics`.

### Memory Interface

v2 uses `ScoreRoundMemory` for perturbation/circle-style optimization so previous best candidates are fetched by score and round.

v3-dev still uses:

```python
solution_memory = NDimensionalMemory(dimensions=["complexity", "performance"], performance_key="score", complexity_key="action")
```

This does not match v2 behavior and can discard high-scoring historical solutions in favor of diversity, which is specifically what v2 avoided.

### Env Manager Interface

The v3-dev perturbation env manager has a mostly complete local structure:

- stage policy controls
- candidate extraction
- checker-result summaries
- `build_text_obs()` calling `perturbation_prediction_evolving` prompt helpers
- `problem_kwargs` storage from reset

However, because the prompt module is missing, this manager is not currently usable at runtime.

### Dataset Loader Interface

`load_perturbation_prediction_data()` exists in v3-dev and reads core fields from parquet `env_kwargs`.

Config keys `reward_metric`, `require_obs_names`, and `strict_finite` exist in YAML, but the audited loader keeps only the main path/shape fields in the problem dict. This may make config overrides fragile unless env/config fallback is used consistently.

## Validation Results

Runtime import checks were attempted with:

```bash
PYTHONPATH=/data_4T_3/rqwang/AlphaApollo-v3-dev PYTHONDONTWRITEBYTECODE=1 python -c "from alphaapollo.core.environments.memory import ScoreRoundMemory"
PYTHONPATH=/data_4T_3/rqwang/AlphaApollo-v3-dev PYTHONDONTWRITEBYTECODE=1 python -c "import alphaapollo.core.environments.prompts.perturbation_prediction_evolving"
PYTHONPATH=/data_4T_3/rqwang/AlphaApollo-v3-dev PYTHONDONTWRITEBYTECODE=1 python -c "from alphaapollo.core.generation.evolving import evolving_main; print('loaded')"
PYTHONPATH=/data_4T_3/rqwang/AlphaApollo-v3-dev PYTHONDONTWRITEBYTECODE=1 python -c "from alphaapollo.core.environments.perturbation_prediction_evolving import build_perturbation_prediction_evolving_envs, perturbation_prediction_evolving_projection"
```

All runtime import checks were blocked by the current shell environment before reaching the target submodule:

```text
ModuleNotFoundError: No module named 'omegaconf'
```

This is an environment limitation, not by itself proof that every target module is broken. Source-level checks still confirm that `ScoreRoundMemory` and the perturbation prompt module are absent from v3-dev.

## Submodule Status

- Perturbation env files: present, source-level migration partial, runtime not verified due missing `omegaconf`.
- Perturbation checker/tools: present, depend on `anndata`, `numpy`, `pandas`, `scipy`; runtime not verified due package-level import blocking at `omegaconf`.
- Prompt module: missing; not usable.
- Env manager: partially migrated; blocked by missing prompt module at runtime.
- Memory: incomplete; `ScoreRoundMemory` missing and solution memory selection not aligned with v2.
- Dataset loader: partially migrated; core loader exists, config passthrough needs follow-up.
- Single-model `evolving_main.py`: partially migrated; prompt dispatch and memory behavior not aligned with v2.
- Multi-model/K-Branch: not verified as migrated; previous review showed it remained informal-math-only.
- Preprocess/run/visualization scripts: missing from v3-dev.
- AlphaApollo_0: no virtual-cell migration detected.

## Work Not Done

No business logic was modified in this audit pass.

No model inference was launched.

No large perturbation dataset was loaded.

No dependency installation was attempted.

No migration fixes were applied.

## Recommended Fix Plan

1. Add v2 `perturbation_prediction_evolving.py` prompt module to v3-dev.
2. Add prompt-module dispatch to v3-dev `evolving_main.py`.
3. Replace hard-coded math prompt usage in aggregation, verifier repeat, policy repeat, and summarization paths.
4. Migrate and export `ScoreRoundMemory`.
5. Switch perturbation/circle-style solution memory to `ScoreRoundMemory`.
6. Fix lightweight perturbation verifier formatting to pass `checker_metrics`, not `question/stderr_summary`.
7. Copy v2 perturbation preprocess, run, and visualization scripts.
8. Recheck config passthrough for `reward_metric`, `require_obs_names`, and `strict_finite`.
9. Run import checks in an environment with project dependencies installed.
10. Run one small debug parquet problem without model generation if possible, then one model-backed smoke test.

## Final Audit Conclusion

`AlphaApollo-v3-dev` currently contains a partial virtual-cell migration. The perturbation environment and some main-loop scaffolding are present, but the migration is not complete and is not currently confirmed usable end to end.

The highest-priority blockers are:

1. missing perturbation prompt module
2. missing prompt dispatch in `evolving_main.py`
3. missing `ScoreRoundMemory`
4. lightweight verifier prompt argument mismatch
5. missing workflow scripts/preprocess utilities



## Alphaapollo Environment Revalidation

Update time: 2026-06-08 20:40 Asia/Shanghai

The user clarified that the correct runtime environment is the conda environment:

```text
/home/rqwang/miniconda3/envs/alphaapollo
```

Python version:

```text
Python 3.12.0
```

The earlier `omegaconf` import blocker was caused by using the wrong shell environment. Revalidation was rerun with:

```bash
PYTHONPATH=/data_4T_3/rqwang/AlphaApollo-v3-dev \
PYTHONDONTWRITEBYTECODE=1 \
/home/rqwang/miniconda3/envs/alphaapollo/bin/python ...
```

### Revalidation Results

Passed:

- Core dependencies import: `omegaconf`, `anndata`, `scipy`, `pandas`, `numpy`.
- `from alphaapollo.core.generation.evolving import evolving_main`.
- Perturbation env entry imports: `build_perturbation_prediction_evolving_envs`, `perturbation_prediction_evolving_projection`.
- Perturbation checker/tools imports.
- Perturbation dataset loader import: `load_perturbation_prediction_data`.
- Syntax compilation for `env.py`, `envs.py`, `projection.py`, `utils/checker.py`, `utils/tools.py`.
- Config parse with OmegaConf: `run.env_name=perturbation_prediction_evolving`, `stage_policy=True`, `policy_env.max_steps=4`.
- Projection smoke test: valid `<answer>{"prediction_file": "x.h5ad"}</answer>` parsed as valid, invalid text parsed as invalid.
- Checker report formatting smoke test with `PerturbationPredictionResult`.
- Candidate selector smoke test: incremental selection picked the valid higher-score candidate `score=0.4`.
- Perturbation memory helper smoke test: `build_perturbation_memory_observation()` and `build_perturbation_memory_action()` produced structured text output.

Still failing:

- Prompt module import:

```text
ModuleNotFoundError: No module named alphaapollo.core.environments.prompts.perturbation_prediction_evolving
```

- `ScoreRoundMemory` import:

```text
ImportError: cannot import name ScoreRoundMemory from alphaapollo.core.environments.memory
```

Observed warning:

```text
pkg_resources is deprecated as an API
```

This warning appears during package import via `alphaapollo.core.generation.verl.__init__`; it does not block the tested functionality.

### Updated Submodule Status

- Perturbation env files: present and importable in the `alphaapollo` environment.
- Perturbation checker/tools: present, importable, and basic helper formatting works.
- Projection: present and basic parsing works.
- Dataset loader: importable; full parquet loading was not exercised.
- Config: readable through OmegaConf with the expected top-level structure `run` and `env.config`.
- `evolving_main.py`: importable and several perturbation helper functions work.
- Prompt module: still missing and remains a blocker for env-manager prompt generation.
- Memory: `ScoreRoundMemory` still missing and remains a behavior mismatch with v2.
- End-to-end model-backed evolution: not run.
- Large h5ad/parquet data path: not run.

### Updated Conclusion

Using the correct `alphaapollo` environment improves the result: the existing v3-dev perturbation env/checker/tools/loader/config pieces are importable and several small helpers behave correctly. The migration is therefore stronger than the first shell-based audit could prove.

However, the migration is still not complete. The remaining blockers are real code gaps, not environment issues:

1. missing perturbation prompt module
2. missing `ScoreRoundMemory`
3. missing prompt dispatch in `evolving_main.py`
4. lightweight verifier prompt argument mismatch
5. missing preprocess/run/visualization workflow files

The current implementation supports parts of the virtual-cell stack, but it is not yet a complete v2-compatible self-evolution workflow.


## 2026-06-08 Core Patch Applied After Revalidation

This section supersedes the earlier "still failing" conclusion for the core prompt and memory gaps. The earlier audit remains above as historical context for the pre-patch state.

### Applied Changes

- Added the perturbation prompt module at `alphaapollo/core/environments/prompts/perturbation_prediction_evolving.py`.
- Added and exported `ScoreRoundMemory` from `alphaapollo.core.environments.memory`.
- Updated `evolving_main.py` to dispatch prompt modules for `perturbation_prediction_evolving` and `informal_math_evolving`.
- Updated perturbation repeat-sampling fallback to use the perturbation prompt formatter and task metadata instead of an informal ad hoc answer prompt.
- Switched perturbation solution memory from `NDimensionalMemory` to `ScoreRoundMemory(score_key="score", round_key="round")` while keeping informal math on `NDimensionalMemory`.
- Added `round` to perturbation solution-memory records in both lightweight-verifier and full-verifier paths.
- Fixed the lightweight perturbation verifier prompt call to pass `method_summary` and `checker_metrics`, matching `PERTURBATION_EVOLUTION_VERIFIER_TEMPLATE`.
- Fixed verifier-disabled perturbation control flow so the lightweight verifier path stores memory and continues to the next evolution round instead of falling into full verifier logic with uninitialized verifier variables.
- Updated `load_perturbation_prediction_data()` to pass through `reward_metric`, `require_obs_names`, and `strict_finite` from parquet `env_kwargs`.
- Confirmed perturbation run/config/script assets are present in v3-dev, including debug/full YAML variants and perturbation run/visualization scripts.

### Revalidation After Patch

All checks below were run with:

```bash
PYTHONPATH=/data_4T_3/rqwang/AlphaApollo-v3-dev PYTHONDONTWRITEBYTECODE=1 /home/rqwang/miniconda3/envs/alphaapollo/bin/python ...
```

Passed:

- `from alphaapollo.core.environments.memory import ScoreRoundMemory`.
- `from alphaapollo.core.environments.prompts import perturbation_prediction_evolving`.
- `from alphaapollo.core.generation.evolving import evolving_main`.
- `evolving_main.get_prompt_module("perturbation_prediction_evolving")` returns the perturbation prompt module.
- `PERTURBATION_EVOLUTION_VERIFIER_TEMPLATE.format(method_summary=..., checker_metrics=...)` formats without missing-key errors.
- `ScoreRoundMemory` store/fetch smoke test orders records by higher score, then later round.
- `load_perturbation_prediction_data()` smoke test with a monkeypatched parquet dataframe preserves `reward_metric`, `require_obs_names`, `strict_finite`, and prediction-layer fields.
- `policy_repeat_sampling(..., env_name="perturbation_prediction_evolving")` smoke test formats a perturbation task prompt with previous solutions, task paths, and memory context using a dummy agent.
- All perturbation YAML configs under `examples/configs/vllm_perturbation_prediction*.yaml` parse with OmegaConf and contain the expected perturbation env config.

Observed warning:

```text
pkg_resources is deprecated as an API
```

This warning still appears during package import through `alphaapollo.core.generation.verl.__init__` and did not block any tested functionality.

### Remaining Gaps Not Covered By This Patch

- No end-to-end model-backed perturbation evolution run was launched.
- No large real h5ad/parquet benchmark load was run.
- No real prediction h5ad artifact was generated and scored through the full checker against benchmark data.
- No SFT/RL/multi-model perturbation workflow was validated.
- `evolving_multi_models.py` was not migrated or tested for perturbation-specific memory/prompt behavior.

### Updated Core Conclusion

The v3-dev virtual-cell / `perturbation_prediction_evolving` core loop is now materially closer to the v2 workflow: prompt module, score-round memory, lightweight verifier formatting, perturbation fallback prompting, checker option passthrough, and config parsing all pass focused smoke tests.

The remaining risk is integration depth rather than the previously identified missing core modules: real-data checker execution and model-backed end-to-end evolution still need to be run before calling the migration production-ready.
