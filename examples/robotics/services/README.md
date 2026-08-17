# Robotics integration demo

This example exercises the production resource composition with the in-process
LIBERO simulator backend and two Streamable HTTP MCP providers.

The LIBERO backend opens the official simulator directly from the prepared
task payload (`benchmark`, `environment_version`, and the suite/BDDL task spec
produced by `alphaapollo.data_preprocess.robotics.prepare_libero`); no
environment service or RPC transport is involved. Install LIBERO
(`https://github.com/Lifelong-Robot-Learning/LIBERO`) plus its MuJoCo/robosuite
dependencies in the workflow environment, install the optional MCP
client/server dependency, start the local provider services, and expose an
OpenAI-compatible model on port `8001`:

```bash
python -m pip install -e ".[mcp]"
./examples/robotics/services/serve_local.sh
python examples/robotics/run_libero_demo.py
./examples/robotics/services/stop_local.sh
```

The two bundled MCP services are deterministic protocol fixtures. Replace the
body of `vla_act` and the perception tools with the deployed VLA/SAM3 calls for
an actual model run; the structured response contracts stay unchanged.

`configs/robocasa_demo.yaml` is the RoboCasa counterpart. The in-process
backend rebuilds the exact prepared scene from the task's
`(task_name, layout_id, style_id, scene_seed)` triplet and takes no backend
options; install RoboCasa (robosuite master + `robocasa` source + downloaded
kitchen assets) in the workflow environment. The bundled demo row was
re-derived on `robocasa-921c9a5+robosuite-5ce6643` — prepared instructions are
version-specific because the environment refuses a scene whose sampled
instruction differs from the prepared one. The demo ships offline `fake`
providers (PandaOmron actions are 12-dim); swap in MCP providers once a
RoboCasa-capable policy service exists.

Backend options in `configs/libero_demo.yaml` control the simulator directly:
`camera_height`/`camera_width` size the offscreen render, `max_episode_steps`
bounds an episode when the prepared task does not carry its own limit,
`image_orientation` selects `raw`, `upright` (default), or `rotate_180` frame
orientation for providers with a fixed training convention, and
`environment_version` (optional) makes the backend refuse tasks prepared
against a different LIBERO checkout.
