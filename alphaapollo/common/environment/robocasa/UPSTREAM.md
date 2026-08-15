# Upstream provenance

- Upstream project: RoboCasa — https://github.com/robocasa/robocasa (MIT license)
- Version targeted: RoboCasa365 v1.0.1 (365 tasks / 2500+ kitchen scenes).
  The exact commit pin is recorded here when the runtime milestone installs
  the source tree; until then the gymnasium entry points
  (`gym.make("robocasa/<task>", ...)`) follow the v1.0.1 README.
- Backend stack: robosuite (ARISE-Initiative, master branch per the RoboCasa
  install instructions) on MuJoCo. Headless rendering runs with
  `MUJOCO_GL=egl` (see `configure_render_backend`).
- Assets: kitchen scene/object assets (~10 GB) are downloaded at runtime via
  `python -m robocasa.scripts.download_kitchen_assets`; on this machine they
  must live under `/data/tangyu/aa_cache` (never `/tmp`).
- This package is original AlphaApollo code written against the upstream
  public APIs (gymnasium wrapper, scene `layout_id`/`style_id`/seed config,
  success predicates). No upstream source is vendored or adapted here.
- Evaluation protocol alignment: the task-suite snapshot (separate
  `data_preprocess` milestone) uses fixed (seed, layout_id, style_id)
  triplets with generator seed 42, matching the ENPIRE (arXiv 2606.19980)
  RoboCasa365 evaluation protocol.
