# Upstream provenance

- Upstream project: RoboCasa — https://github.com/robocasa/robocasa (MIT license)
- Version pinned: **RoboCasa365 v1.0.1**, `main` branch tarball via
  `codeload.github.com` (sha256
  `dd7e31d53e2fca5bb11eda08ef873ae994dca03703b51c33676fd15280390f74`,
  fetched 2026-08-15), installed editable from
  `/data/tangyu/aa_cache/robocasa-src/robocasa`.
- Backend stack (all asserted by robocasa 1.0.1 at import): **robosuite 1.5.2**
  (PyPI wheel; robocasa asserts `>=1.5.2`), **mujoco 3.3.1**, **numpy 2.2.5**.
- Environment creation goes through `robocasa.utils.env_utils.create_env`
  (robosuite `make` with `layout_ids`/`style_ids`/`seed`); the
  `gym.make("robocasa/<task>")` gymnasium wrapper is PandaOmron/GR00T-oriented
  and is intentionally not used.
- Assets: kitchen scene/object assets (~10 GB) are downloaded at runtime via
  `python -m robocasa.scripts.download_kitchen_assets` (source: utexas.box.com);
  on this machine they must live under durable storage, never `/tmp`.
- Headless rendering on GPU servers runs with `MUJOCO_GL=egl` (see
  `configure_render_backend`).
- This package is original AlphaApollo code written against the upstream
  public APIs (scene `layout_id`/`style_id`/seed config, `ep_meta["lang"]`
  instructions, `_check_success` predicates). No upstream source is vendored
  or adapted here.
- Evaluation protocol alignment: the task-suite snapshot (see
  `data_preprocess/benchmarks/robocasa/generate_snapshot.py`) uses fixed
  (scene_seed, layout_id, style_id) triplets derived from generator seed 42,
  matching the ENPIRE (arXiv 2606.19980) RoboCasa365 evaluation protocol.
