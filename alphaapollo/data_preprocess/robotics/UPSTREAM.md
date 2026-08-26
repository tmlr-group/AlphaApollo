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
`safe_globals` allowance to the serialized LIBERO import session; it neither
sets `weights_only=False` globally nor modifies the official checkout.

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

## RoboCasa upstream and provenance boundary

This file records what generated
`snapshots/robocasa365_tasks.jsonl` and what it takes to regenerate it; the
execution backend that consumes the triplets is owned by the execution
slice of issue #252.

- Upstream project: RoboCasa — https://github.com/robocasa/robocasa (MIT license)
- Version pinned for snapshot generation: **robocasa@921c9a5** (the
  checkout the execution backend validates against; the committed snapshot
  was regenerated on it) + **robosuite@5ce6643**. An earlier build on the
  v1.0.1 `main` tarball (sha256
  `dd7e31d53e2fca5bb11eda08ef873ae994dca03703b51c33676fd15280390f74`) is
  what the `robocasa` conda env first installed; same asset overlay.
- Backend stack: **robosuite master** (the 1.5.2 PyPI wheel is insufficient —
  robocasa 1.0.1 calls `load_model_on_init` and other master-only kwargs, so
  the tarball above's asserts are a lower bound only), **mujoco 3.3.1**,
  **numpy 2.2.5** (the latter two asserted by robocasa at import).
- Environment creation goes through `robocasa.utils.env_utils.create_env`
  (robosuite `make` with `layout_ids`/`style_ids`/`seed`); the
  `gym.make("robocasa/<task>")` gymnasium wrapper is PandaOmron/GR00T-oriented
  and is intentionally not used.
- Assets: kitchen scene/object assets (~10 GB) are downloaded at runtime via
  `python -m robocasa.scripts.download_kitchen_assets` (source: utexas.box.com);
  keep them on durable storage, never a wiped-on-reboot temp directory.
- Headless rendering on GPU servers runs with `MUJOCO_GL=egl` (see
  `configure_render_backend`).
- This package is original AlphaApollo code written against the upstream
  public APIs (scene `layout_id`/`style_id`/seed config, `ep_meta["lang"]`
  instructions, `_check_success` predicates). No upstream source is vendored
  or adapted here.
- Evaluation protocol alignment: the task-suite snapshot (see
  `generate_robocasa_snapshot.py` in this package) uses fixed
  (scene_seed, layout_id, style_id) triplets derived from generator seed 42,
  matching the ENPIRE (arXiv 2606.19980) RoboCasa365 evaluation protocol.
  The committed rows are prepared with
  `environment_version="robocasa-921c9a5+robosuite-5ce6643"`, and the
  generator's phase-two build replicates the backend factory call so the
  recorded instructions validate against it by construction.
- Derived manifest, not the official datasets: the snapshot is an
  AlphaApollo task-suite manifest for evaluation; the official RoboCasa
  demonstration datasets (LeRobot trajectory data for VLA training —
  pretraining 300 tasks, target 50 tasks) are a different artifact and out
  of scope for this slice. Provenance (protocol, seed, pins, horizon
  sourcing) is recorded in `snapshots/robocasa365_tasks.meta.json` beside
  the rows.
- Per-task horizons come from the official `dataset_registry` that ships
  with the pinned robocasa checkout (offline, no dataset download): 317
  tasks have an official entry; the remaining 53 (composite tasks without
  a dataset, named in the sidecar meta) keep the env constructor default.
  `generate_robocasa_snapshot.py --check` re-derives every committed row
  through the factory call and refuses on any mismatch.
