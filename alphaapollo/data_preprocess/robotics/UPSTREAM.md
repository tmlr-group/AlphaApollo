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
