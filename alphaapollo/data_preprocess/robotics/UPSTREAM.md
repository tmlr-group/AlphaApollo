# Upstream provenance for the committed task-suite snapshot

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
