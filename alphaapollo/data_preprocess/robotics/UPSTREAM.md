# Upstream provenance for the robotics preparers

Each benchmark under this package records its own upstream pins, license
boundary, and asset story below. The sections are independent: a preparer
documents only the upstream it reads, and neither vendors upstream source.

## LIBERO upstream and provenance boundary

AlphaApollo registers the official repository as `third_party/libero`, pinned
to `8f1084e3132a39270c3a13ebe37270a43ece2a01`. `prepare_libero.py` reads only
that checkout through `get_benchmark_dict()` and generates one row per Task and
Initial State. It does not accept caller-supplied Task metadata or source paths,
download Demonstrations, convert trajectories, or start the Simulator.

```text
AlphaApollo gitlink
        │
        ▼
third_party/libero @ 8f1084e...
        │
        ├── Task registry and language
        ├── BDDL, Initial States, and assets
        └── optional Demonstration provenance
                │
                ▼
         Prepared Dataset
```

Upstream surfaces describe different artifacts under different licenses:

- Official project: https://github.com/Lifelong-Robot-Learning/LIBERO
- The repository `LICENSE` covers the LIBERO code under MIT.
- The repository README states that the released LIBERO datasets use CC BY 4.0.
- The Hugging Face card at
  https://huggingface.co/datasets/yifengzhu-hf/LIBERO-datasets declares
  Apache-2.0 in its metadata.

Those statements do not establish that one license applies equally to code,
Task definitions, Initial States, assets, and Demonstrations. The preparer
therefore records `unverified` license and ownership values by default; callers
may set explicit values only when the selected official artifacts provide the
corresponding evidence.

`source_revision` is derived from the actual submodule `HEAD` and recorded in
the manifest and prepared rows. Preparation refuses a different revision,
tracked source changes, hidden index flags, and untracked files that can affect
the benchmark import or generated metadata. It permits downloaded
Demonstrations and other runtime outputs because those files are not read by
this pipeline.

`environment_version` is a separate runtime compatibility label required by
the shared robotics task schema. It neither selects source files nor proves the
runtime identity. The Evaluation Profile owns the expected Simulator/runtime
revision, and formal preflight must reject disagreement among the Profile,
prepared task, and executing Backend.

The official benchmark `Task` record uses `language` for the instruction and a
separate `problem="Libero"` label. The preparer writes `language` to the public
`statement` and preserves `problem` as private source metadata. Demonstration
HDF5s are a separate optional download, so their presence does not affect
`source_record_id` or `task_uid`.

LIBERO remains an optional robotics dependency rather than an AlphaApollo
package extra. Its benchmark import requires the dedicated robotics runtime
stack, while the BDDL, Initial-State, and asset directories are consumed
straight from the pinned submodule. Initialize it with:

```bash
git submodule update --init --depth 1 third_party/libero
```

The pinned checkout calls `torch.load()` without `weights_only`. PyTorch 2.6+
changed that default while the committed Initial-State files contain NumPy
arrays. AlphaApollo keeps the safer loader enabled and scopes a NumPy-only
`safe_globals` allowance through one compatibility context shared by dataset
preparation and runtime reset. A shared lock serializes that process-wide
allowance; AlphaApollo neither sets `weights_only=False` globally nor modifies
the official checkout.

## LIBERO-Pro distribution boundary

`prepare_liberopro.py` targets the RLinf distribution `rpent-liberopro==0.1.1`
and records `https://github.com/RLinf/LIBERO-PRO` as the canonical source URI.
The supported surface is intentionally narrower than the package registry: only
the 16 static perturbation suites formed by `spatial`/`object`/`goal`/`10`
crossed with `swap`/`task`/`lan`/`object` are accepted. Base LIBERO suites,
historical trigger/OOD suites, and dynamic `*_temp` suites are different
contracts and are refused.

The distribution metadata labels the package MIT and declares the simulator
stack as dependencies. That package license does not by itself establish the
license of every BDDL task, initial-state file, generated metadata export, or
downstream prepared dataset. The preparer therefore leaves dataset and original
content provenance as `unverified` unless the caller has separate evidence.

The canonical package mode reads task records and initial-state counts through
`liberopro.liberopro.benchmark.get_benchmark_dict()`. It does not start an
environment, copy packaged assets, or hash selected state tensors. Metadata mode
cross-checks caller-supplied task identity against the same pinned API. Both
modes keep package version and environment version explicit so a row prepared
for another distribution cannot be accepted as executable LIBERO-Pro data.

The `0.1.1` wheel's registry is a rename fork of LIBERO's: it registers the
five official base suites (`libero_spatial`, `libero_object`, `libero_goal`,
`libero_90`, `libero_10`) alongside the perturbation suites, and its base-suite
tasks carry the same `name`, `bddl_file`, and `init_states_file` values as the
official ones while resolving against its own asset tree (both packages build
every task with `problem_folder=<suite name>`, and `get_libero_path` reads
`~/.liberopro/config.yaml` rather than `~/.libero/config.yaml`). A base-suite
row therefore cross-checks cleanly against the wrong package. That is why
`benchmark` — not the suite name and not the task fields — is what selects the
package in `common/execution/robotics/backends/libero.py`, and why the
`package_distribution`/`package_version` fields this preparer writes are read
back at reset.

The published `0.1.1` wheel was measured on August 18, 2026. Four registered
tasks deserialize to zero initial states: `libero_spatial_task` indexes 3 and 7,
`libero_10_task` index 2, and `libero_10_object` index 4. The preparer records
that defect beside its suite allowlist and refuses those rows. It does not skip
them or publish a canonical suite with a silently smaller task set.

## RoboCasa365 upstream and provenance boundary

This section records what generates
`snapshots/robocasa365_target50.jsonl`, what it takes to regenerate it, and
the pins the execution backend validates against (`alphaapollo/common/execution/robotics/backends/robocasa.py`).

- Upstream project: RoboCasa365 — https://github.com/robocasa/robocasa
  (code MIT; assets and datasets CC BY 4.0).
- Version pinned: **robocasa@921c9a5736a8** (the 12-hex form of the
  Profile's 40-hex `benchmark_revision`; `environment_version` and
  `source_revision` carry the same commit as a full 40-hex SHA — see the
  evaluation-protocol bullet below) (`version="1.0.1"` in its
  `setup.py`; the upstream `v1.0` tag `8f3c96ec8d` pre-dates the 1.5×
  horizon update, so the commit is pinned, not the tag) +
  **robosuite@5ce6643** (master — the PyPI 1.5.2 wheel is insufficient:
  robocasa 1.0.1 calls `load_model_on_init` and other master-only kwargs).
- Runtime stack: robocasa v1.0.1 itself asserts mujoco 3.3.1 and numpy
  2.2.5 at import (upstream code — AlphaApollo enforces no versions). The
  LIBERO set under `requirements/robotics/` pins an incompatible
  mujoco/robosuite and must not be reused; the robocasa runtime is a
  separate environment, and a `--env robocasa` entry for
  `requirements/robotics/install.sh` is pending the runtime follow-up. No
  pyproject extra, same policy as LIBERO.
- Environment creation goes through
  `robocasa.utils.env_utils.create_env`. Pinned scenarios pass
  `split=None` with explicit `layout_and_style_ids=[(layout, style)]` —
  the upstream split branches discard a pinned pair — and pin the object
  pool through `obj_instance_split` (`"pretrain"` = the leaderboard-matched
  2,500-scene pool, `"target"` = the 10 disjoint diagnostic scenes). The
  `gym.make("robocasa/<task>")` gymnasium wrapper resets in its constructor
  and hard-codes one embodiment converter; it is intentionally not used.
- Embodiment: the `create_env` default `PandaOmron` with the composite
  controller (12-D action: 6-DoF EEF, gripper, 4-D base motion, mode
  switch) at `control_freq=20`. Camera resolution — adjudicated
  2026-09-02 from the reference forks — is **256×256**: the official π eval
  (`robocasa-benchmark/openpi`, `examples/robocasa/main.py`) builds envs via
  `gym.make("robocasa/<task>")` with no camera overrides, and the pinned
  repo's GR00T-convention gym wrapper hardcodes 256×256
  (`robocasa/wrappers/gym_wrapper.py`); the 128×128 figure is only the raw
  `create_env` default, which no official eval uses. The canonical profile
  and the render-resolution gate therefore pin 256 (the policy side resizes
  with padding to 224 either way, matching the fork client). The
  visual-randomization defaults (`generative_textures=None`,
  `randomize_cameras=False`, ...) are the create_env defaults and still
  need the same confirmation treatment.
- Evaluator-agenda numbers from the reference forks (read 2026-09-02, all
  against `robocasa-benchmark/openpi@main` at that date): the served π0 emits
  native chunks of **50** actions (`src/openpi/models/pi0_config.py`
  `action_horizon: int = 50`; none of the fourteen
  `pi0_robocasa_*`/`pi05_pretrain_*` TrainConfigs in
  `src/openpi/training/config.py` override it — they set only `max_token_len`),
  the official eval client replans every **5** steps
  (`examples/robocasa/main.py` `replan_steps: int = 5`, consuming
  `action_chunk[:5]` per inference and resizing each camera with padding to
  224), and environment actions are 12-D (`src/openpi/policies/robocasa_policy.py`
  `RobocasaOutputs` slices `actions[:, :12]`). These numbers gate the future
  RoboCasa method adapter (#418 Proposal 3), not this preparer.
- Assets: kitchen scene/object assets (~10 GB) are downloaded at runtime
  via `python -m robocasa.scripts.download_kitchen_assets`
  (utexas.box.com); keep them on durable storage, never a wiped-on-reboot
  temp directory. Headless rendering on GPU servers runs with
  `MUJOCO_GL=egl`.
- This package is original AlphaApollo code written against the upstream
  public APIs (scene `layout_id`/`style_id`/`obj_instance_split`/seed
  config, `ep_meta["lang"]` instructions, `_check_success` predicates). No
  upstream source is vendored or adapted here.
- Evaluation protocol alignment (#418): the snapshot records the official
  `target50` task set (18 atomic_seen + 16 composite_seen + 16
  composite_unseen) sampled on the `pretrain` scene split — the
  leaderboard-matched setting — with 50 scenarios per task (the reference
  harness default) under the ENPIRE (arXiv 2606.19980) task-stable-seed
  protocol from generator seed 42. Rows are prepared with
  `environment_version="robocasa-<40-char sha>+robosuite-<40-char sha>"`
  (full commit SHAs only — short shas cannot be cross-checked unambiguously);
  the generator's phase-two build replicates the backend factory call so the
  recorded instructions validate against it by construction. Preparation
  requires the `.meta.json` sidecar and refuses when its measured
  robocasa/robosuite commits disagree with the requested identity, so rows
  generated on an arbitrary runtime cannot be published under the official
  profile revision (PR #434 review). `generate_robocasa_snapshot.py --check`
  re-derives every committed row through the full protocol — the sidecar's
  seed rule and split sampling decide the pair, the pinned replay decides
  the instruction — and rejects duplicate row ids, non-canonical
  `<task>-<index>` ids, and any task whose scenario indices are not exactly
  `range(scenarios_per_task)`, so replacement-by-duplication fails the same
  way truncation does (PR #434 review).
- Per-task horizons come from the official `dataset_registry` that ships
  with the pinned checkout (offline, no dataset download); every target50
  task has an official entry, so the sidecar's `horizon_env_default` list
  is expected to be empty for the committed snapshot.
- Derived manifest, not the official datasets: the snapshot is an
  AlphaApollo task-suite manifest for evaluation; the official RoboCasa
  demonstration datasets (LeRobot trajectory data for VLA training —
  pretraining 300 tasks ≈2,097 h, target 50 tasks 193 h) are a different
  artifact and out of scope. Provenance (protocol, seed, task set, split,
  pins, horizon sourcing) is recorded in
  `snapshots/robocasa365_target50.meta.json` beside the rows.
- Recorded deviations from the official protocol: the canonical profile
  settles each episode with one 12-zero action step before the policy acts
  (the official protocol has no settling phase; the shared profile schema
  requires at least one step), and AlphaApollo derives episode reset seeds
  from the prepared per-scenario rows rather than a run-wide constant.
- OpenPI action execution follows the pinned RoboCasa gym wrapper as well as
  the fork's output slice: after validating all 50×12 finite predictions,
  adapter revision `alphaapollo-openpi-robocasa-v3` maps gripper index 6 and
  control-mode index 11 to -1 below 0.5 and +1 otherwise. The backend consumes
  native robosuite commands directly, so omitting the wrapper's conversion
  selects the wrong mode for positive predictions below 0.5. The other ten
  channels are preserved; action provenance records the external wrapper pin
  and conversion. This is model-output translation, separate from #431's
  agent manipulation tools. Revision v3 was compared directly with the pinned
  `PandaOmronKeyConverter.unmap_action`: both float32 and float64 50×12 chunks,
  including predictions on and around 0.5, produced exactly equal commands.
- Scored-path status: the canonical profile and backend compose under the
  *fake* driver (the offline route the composition test pins), and the
  method adapter no longer blocks: the OpenPI chunk gate selects the
  adapter identity per benchmark (this Profile's `prediction_horizon: 50`
  matches `RoboCasaOpenPIAdapter`'s native chunk; LIBERO keeps its own 10),
  and the compose path builds the 12-D RoboCasa OpenPI adapter. The shared
  OpenPI client's revision gate is keyed the same way: compose offers the
  selected adapter's fork pin as the accepted revision set (the client's
  own default remains the LIBERO pin), and a compose-level test replays the
  real pre-network identity gate on that wiring — a review round found every
  robocasa composition dying at the client's single hard-coded LIBERO pin
  before the adapter was reachable, invisible to tests that stubbed the
  policy class. RoboCasa requires `deployment.options.lifecycle: external`:
  the repository's managed launcher and server remain pinned to LIBERO, so
  composition rejects a RoboCasa managed deployment before starting resources.
  Supporting a managed RoboCasa server is separate deployment work. The
  pre-v3 adapter was validated end-to-end on the real runtime (A800, GPU): backend
  → projection → adapter → fork pi05 server → 50×12 actions → backend
  execute, steady-state inference 0.08–0.11 s. Past that, under any real
  driver `robotics_evaluation` still refuses every prepared RoboCasa row. The
  rows deliberately carry no `task_index`/`initial_state_index` (mapping
  scenarios onto them would contradict the backend and the planner), so
  planning refuses at "invalid task_index" first; past that, three more
  blockers all need a robotics-evaluator decision rather than a preparer
  fix. (1) Rows carry `simulator_seed` and `max_episode_steps` for the
  agent-environment path, and `PROFILE_OWNED_OPTION_KEYS` rejects both in
  `backend_metadata` — the per-scenario seed and per-task horizon must
  become expressible in `EpisodeSpec`. (2) The planner models one Task with
  interchangeable Initial States that must share their metadata, while a
  RoboCasa scenario is a distinct scene (layout, style, seed, and
  instruction all differ): whether scenarios become Tasks (one rollout
  each) or the agreement invariant gains a benchmark-scoped exception is an
  evaluator-semantics decision. (3) `reset_seed` comes from the
  Profile-wide `simulator_seed` on that path, never the row's scenario
  seed, so the pinned build would not reproduce the prepared instruction.
  The agent-environment path (`_bind_robot_episode`: task_payload
  simulator_seed / max_episode_steps) is today the only runnable consumer.
  Two further issue promises are not implemented: placement-failure
  resampling at reset (the controller records a failed reset as invalid
  evidence instead), and per-task sharding (`run.py` refuses `--shard`); the
  target-split secondary diagnostic profile is not yet delivered. All three
  items belong on the #418 review agenda alongside the seed decision.
- Known follow-ups on the runnable agent-environment path: the shared
  manipulation primitives (`set_gripper`, `move_to`, `rotate_wrist`, `retreat`)
  emit LIBERO's 7-D action shape and fail the RoboCasa backend's 12-D check —
  granting them for RoboCasa needs per-backend action templates or gating;
  episode video recording (the #402 upright path) is LIBERO-private and not
  wired for RoboCasa; and the ~10 GB asset tree's identity is unrecorded —
  a differently-provisioned host can shift object pools (the backend fails
  closed on the instruction check), so `--check` should run on the
  evaluation host before scored runs and an asset digest belongs in the
  sidecar.
- Known follow-up in the adapter layer: `RoboCasaOpenPIAdapter` is a
  deliberate self-contained mirror of `LiberoOpenPIAdapter` (each file is an
  auditable pinned contract for one fork; see the adapter's module docstring).
  The ~400-line shared skeleton should be extracted in its own mechanical
  change once a third benchmark's adapter or a reviewer request makes the
  shared shape stable; until then the mirrored failure-path tests are the
  drift guard.
- Real-runtime evidence (robocasa 1.0.1 + mujoco 3.3.1 + numpy 2.2.5, EGL on
  one A100): the backend's sample→replay→reset→step→oracle→close chain ran
  live for one atomic scenario (12-D PandaOmron actions, three 128×128
  cameras with populated intrinsics — run before the 2026-09-02 resolution
  adjudication above; the canonical profile now pins 256×256; instruction reproducibility held
  byte-identically across independent environments); the generator CLI
  produced a two-task composite snapshot whose rows re-derived identically;
  and `prepare_robocasa` consumed those real rows into a dataset whose
  public face carries no scenario fields. Still pending: the full 2,500-
  scenario sweep and the formal smoke gates. Note that `--check` refuses
  truncated `--limit` smokes by design (the sidecar names the full task
  set); only a full sweep is checkable — verify smoke rows by direct
  replay instead.
- **Regeneration status:** the committed snapshot is produced inside the
  robocasa robotics runtime by
  `python -m alphaapollo.data_preprocess.robotics.generate_robocasa_snapshot`
  (a full default sweep: target50, pretrain split, 50 scenarios per task,
  seed 42 — thousands of scene constructions; budget hours and durable
  asset storage). A long sweep may run as N parallel processes with
  `--shard I/N --output shard_i.jsonl` followed by
  `--merge-shards shard_*.jsonl --output <snapshot>`: every row derives its
  RNG from its own scenario seed, so the merged file is byte-identical to a
  serial sweep (pinned by test), and the merge itself validates shard and
  protocol agreement, exact task/index coverage, the seed rule, and
  identical measured upstream pins before writing the canonical pair.
  Until that run lands, the preparer's default snapshot
  path is absent and `--data-source` carries a locally generated file.
