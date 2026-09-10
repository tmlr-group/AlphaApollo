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

## CALVIN upstream and provenance boundary

CALVIN is two repositories, and AlphaApollo pins them independently:

| Gitlink | Revision | Owns |
| --- | --- | --- |
| `third_party/calvin` | `fa03f01f19c65920e18cf37398a9ce859274af76` | benchmark, LH-MTLC protocol, task oracle config, language annotations |
| `third_party/calvin_env` | `797142c588c21e76717268b7b430958dbd13bf48` | the PyBullet simulator, scenes, robot, cameras |

```bash
git submodule update --init --depth 1 third_party/calvin third_party/calvin_env
```

### Why the vendored gitlink is refused

`calvin` vendors `calvin_env` as its own submodule, and that gitlink records
`1431a46bd36bde5903fb6345e68b5ccc30def666` (2022-04-29) — seven commits behind
`calvin_env` `main`, four of which change rollout behaviour:

| `calvin_env` commit | What it changes |
| --- | --- |
| `6e7ceaa` | `get_env(..., scene=…)` actually assigns the merged `render_conf.scene`; before it, requesting a scene silently kept the previous one |
| `27a27a2` | `relative_to_absolute` copies the action before scaling, so the environment stops mutating the caller's action array in place |
| `5a0eb8a` | adds dict-form actions and joint-space control, changing `Robot.apply_action` semantics |
| `797142c` | resets lights before buttons and derives button state from light state — *"fix bug in button during rollouts"*, on the `turn_on_led` / `turn_off_led` path |

The documented upstream Quick Start (`git clone --recurse-submodules` then
`sh install.sh`) lands on the stale revision, so a checkout that merely looks
official can carry all four defects. AlphaApollo pins `797142c` deliberately:
between reproducing an old defect and running correct code, the recorded pins
make the choice auditable either way, and `27a27a2` in particular is required
for honest evidence — without it an action logged after `env.step` is the
scaled value, not what the policy emitted.

Because `calvin`'s own gitlink still points at `1431a46`, an initialized
`third_party/calvin/calvin_env` working tree would put a second, older simulator
on the import path and make "which simulator ran" undecidable from the pins.
`require_pinned_source()` refuses that state rather than preferring one silently.
Leave it deinitialized:

```bash
git -C third_party/calvin submodule deinit -f calvin_env
```

This is a comparability-versus-correctness call, and it is recorded rather than
inherited. No survey has been done of which `calvin_env` revision published
leaderboard numbers were produced on, so any AlphaApollo number must name both
pins instead of claiming parity with published results.

### What the preparer reads

`prepare_calvin.py` enumerates the official evaluation chains by executing
upstream `calvin_agent.evaluation.multistep_sequences.get_sequences(1000)` from
the pinned checkout. It reads no `.npz` frames, downloads no corpus, and starts
no simulator; a chain's `(robot_obs, scene_obs)` is reconstructed at reset from
its symbolic initial condition, exactly as `evaluate_policy.py` does.

Importing that module the ordinary way is not possible for a metadata build:
`calvin_agent.evaluation.utils` reaches `calvin_agent.models.mcil` and pulls in
torch, pytorch-lightning, hydra, OpenCV and pyhash. `multistep_sequences`
depends on exactly one upstream name, `temp_seed`, so `_prepare_calvin/
checkout.py` executes that single function straight out of the pinned `utils.py`
source and loads `multistep_sequences.py` itself unmodified. No upstream
enumeration logic is retyped into this repository; the shim refuses to run if
upstream's `temp_seed` ever grows a decorator it does not expect.

`get_sequences` fans work out over a `ProcessPoolExecutor` whose worker function
is pickled by qualified name, so preparation requires the `fork` start method
and says so rather than failing inside a worker.

Two properties of the official enumeration are load-bearing and were measured at
the pinned revision rather than assumed:

- `get_sequences(N)` for `N != 1000` is **not** a prefix of the official 1,000.
  Upstream allocates chains across the 192 valid initial conditions with
  `np.array_split(range(N), 192)`, so a smaller `N` redistributes every state's
  quota. Shard by slicing prepared rows; never regenerate a smaller list.
- The result is independent of worker count, so a build is reproducible across
  machines with different CPU counts.

### Chain privacy

The prepared row is one chain, but a chain is private evaluator state. Upstream
`rollout` hands the policy `val_annotations[subtask][0]` for the current subtask
alone and calls `model.reset()` at each boundary. In this repository `statement`
is model-visible, so it carries the first subtask's instruction and nothing
else; the remaining four ride in the private `env_payload`.

`source_record_id` is public too, so it is `<suite>:<chain index>:<content
digest>` rather than the spelled-out chain: an identity string listing all five
subtask names would leak subtasks 2-5 just as effectively as the statement
would. `require_private_chain` enforces both fields, and preparation fails
rather than publishing a leaking row.

### Split labels are not part of dataset identity

`§4.1` of the governing issue sketches a `split` field on the prepared row. The
preparer deliberately omits it. `get_sequences` does not depend on the training
split, LH-MTLC always evaluates in scene **D**, and the D / ABC / ABCD label
describes which environments a *checkpoint* was trained on. Folding it into the
row would mint different `task_uid`s for byte-identical chains. The label and
the on-disk corpus path belong to the evaluation profile and run manifest, which
is where a reported number names its training split.

### Task count

The official leaderboard labels its LH-MTLC tables "(32 tasks)" while
`new_playtable_tasks.yaml`, `new_playtable_validation.yaml` and
`multistep_sequences.tasks` all declare 34. Enumerating the official 1,000
chains at the pinned revision shows **all 34 tasks occur**, so the discrepancy is
not explained by tasks that the seeded chains never reach. Per-task
`success / total` must therefore be reported over 34 tasks, and any comparison
with a leaderboard row must say so.

### Known upstream defect, observed and not corrected

[calvin#41](https://github.com/mees/calvin/issues/41) reports switched block
coordinates in scenes A and C, and it reproduces at these pins:
`PlayTableScene.get_obs()` fills the block section of `scene_obs` in YAML
declaration order, which is pink/blue/red in scene A and blue/red/pink in scene
C rather than the documented red/blue/pink.

`parse_scene_obs` uses the same order, so the round trip inside one scene is
self-consistent, and LH-MTLC always evaluates in scene **D**, where the order is
correct — the official protocol is unaffected. What is affected is the semantic
reading of `scene_obs` in the A and C *training* data. AlphaApollo records the
defect and does not correct it: reordering would diverge from every published
number.

### Licence boundary

- Official projects: https://github.com/mees/calvin and
  https://github.com/mees/calvin_env
- Both repositories carry an MIT `LICENSE` covering their code.
- The dataset terms are stated only on the project download page
  (http://calvin.cs.uni-freiburg.de/), separately from the code licence.

Those statements do not establish one licence for code, task definitions,
annotations, and the recorded play corpus alike, so the preparer records
`unverified` licence and ownership by default. Callers may set explicit values
only with evidence for the specific artifacts they prepared.

`environment_version` defaults to `calvin-<sha>+calvin_env-<sha>` because a
CALVIN result is only interpretable against the pair; reporting one revision
would hide exactly the divergence documented above. As with LIBERO it is a
runtime compatibility label, not proof of runtime identity: the evaluation
profile owns the expected revisions and preflight must reject disagreement
between profile, prepared task, and executing backend.

## LIBERO-Pro upstream and provenance boundary

Native LIBERO-Pro follows issue #463 and profile `liberopro_native_v1`:

- Official source: `Zxy-MLlab/LIBERO-PRO` at
  `13613f0cc90e3869b157d34f7a88e7d6041cd423`, installed as `third_party/liberopro`.
- Published assets: `zhouxueyang/LIBERO-Pro` at HF revision
  `c86fc3b8293185a6f373677018ff3e37f8391602`.
- The complete native benchmark contains 16 `object/swap/lan/task` cells;
  unpublished `*_env` cells are outside its denominator.
- `prepare_liberopro --prepare-assets` creates the AlphaApollo input manifest
  from downloaded files only after checking their pinned upstream identities.
  This manifest is not supplied by the HF dataset. The command also writes
  verified upstream tree metadata for offline preparation.
- Task preparation validates the Pro checkout revision and source integrity before
  importing its registry, and validates asset contents before loading initial states.
  The runtime requires each prepared asset path to match its registry task as well
  as its recorded hash before reset.
- The Python preparer includes `environment_version` in the build identity. Reusing
  a build with a different version is rejected; use a separate output root or
  explicitly rebuild with `if_exists="refresh"`. Builds created before this field
  was fingerprinted also require rebuilding.

See [asset preparation commands](../README.md#prepare-libero-pro-task-metadata).
No packaged LIBERO-Pro distribution is an accepted source of benchmark identity.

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
  execute, steady-state inference 0.08–0.11 s. Prepared builder v3 also feeds
  `robotics_evaluation` through `initial_state_selection: prepared_scenario`.
  Sorted task names define category indexes within each suite; contiguous
  scenario indexes define rollouts within a category. Each EpisodeSpec uses
  the row's seed, instruction, layout and style, native initial state 0,
  and its task's horizon (bounded by the profile's suite ceiling). Scenarios
  remain rollouts of one statistical Task. LIBERO retains its Initial State
  semantics. The profile seed declares the snapshot generator seed; it is
  checked against sidecar-derived metadata, not substituted for a row seed.
  This check does not independently regenerate or certify the snapshot.
  Rebuild old prepared datasets with builder v3; `--suite all` produces the
  multi-suite input required by the canonical profile. Old rows are rejected
  rather than inferred. Both entry points consume the same row seed and
  policy budget. Native reset evidence measures the installed source commits
  and tracked checkout cleanliness before publishing runtime provenance;
  injected test factories and source archives without Git evidence cannot
  establish formal provenance. Archive installs can still run diagnostics.
  On 2026-09-08, two captured native scenes (ArrangeBreadBasket seed 446562792,
  horizon 4350; ArrangeTea seed 311432850, horizon 2250) passed planner →
  backend reset → one settling step → one 12-D policy action → evidence on
  A800 with OSMesa. Missing runtime provenance was rejected in formal mode.
  This was a diagnostic smoke without a model, not a success-rate evaluation
  or certification of the installed source archives. The preparer/loader
  integration is separately covered by constructed snapshots.
  Two further issue promises are not implemented: placement-failure
  resampling at reset (the controller records a failed reset as invalid
  evidence instead), and per-task sharding (`run.py` refuses `--shard`); the
  target-split secondary diagnostic profile is not yet delivered. All three
  items remain follow-up work.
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
- **Third RNG layer (2026-09-05, found by the first full sweep's
  re-derivation check):** robocasa's scene construction consumes the
  *global* numpy stream in fixture geometry (counter collision-block rgba
  in `models/fixtures/counter.py`), which shifts placement retries and with
  them the seeded env rng's consumption sequence — so the objects placed
  into a scene (and any instruction naming them) drifted with process
  history, even though instance selection itself draws from the seeded env
  rng that `create_env`'s seed covers. The generator's two build phases and
  the backend factory now pin `np.random.seed(scenario_seed)` before every
  `create_env` call, removing that coupling. **This is necessary but not
  sufficient:** independent re-measurement found residual intermittent
  drift in fixture geometry even with the pin in place — the fourth source
  is scene assembly iterating objects in `id()` order, which differs per
  process and per build, so assembled geometry can differ even with every
  RNG stream pinned. It is not eliminable from the integration side; the
  authoritative
  gate is therefore full re-derivation — a snapshot lands only if its rows
  rebuild identically — and regeneration must start from a clean sweep
  directory. Generated sidecars now declare integer `protocol.version: 2`,
  identifying the global-numpy pin before both scene builds. `--check`,
  `--merge-shards`, and `prepare_robocasa` reject missing, malformed, or
  unsupported versions before rebuilding scenes or publishing output. Old
  snapshots and shards must be regenerated as row/sidecar pairs; do not
  add the version field to old data. Prepared datasets must then be rebuilt
  with builder version 4, whose build options record the snapshot protocol
  version so an older prepared build is not silently reused. This version
  records construction semantics, not a successful re-derivation; `--check`
  remains necessary. Any snapshot generated before this fix is invalid for
  tasks whose scenes or instructions name sampled objects.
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
