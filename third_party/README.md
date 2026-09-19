# Third-party dependencies

Third-party source dependencies are pinned and reviewed at the repository
boundary. Do not modify code inside a submodule; update its recorded revision in
a dedicated dependency change with licensing and regression evidence.

## Official LIBERO

- Path: `third_party/libero`
- Upstream: `https://github.com/Lifelong-Robot-Learning/LIBERO.git`
- Code license: MIT (`third_party/libero/LICENSE`)
- Pinned revision: `8f1084e3132a39270c3a13ebe37270a43ece2a01`

Initialize and verify the checkout from the repository root:

```bash
git submodule update --init --depth 1 third_party/libero
test "$(git -C third_party/libero rev-parse HEAD)" = \
  "8f1084e3132a39270c3a13ebe37270a43ece2a01"
```

The LIBERO simulator remains an optional robotics dependency. Its dedicated
runtime environment must put this checkout on `PYTHONPATH`, provide a
non-interactive `LIBERO_CONFIG_PATH`, and install the MuJoCo/robosuite stack.
The submodule contains source and benchmark assets, not demonstration datasets.
LIBERO-Pro remains a separate `rpent-liberopro==0.1.1` package dependency.

## Official OpenPI

- `openpi/` pins Physical Intelligence's OpenPI at
  `15a9616a00943ada6c20a0f158e3adb39df2ccac`. The source is Apache-2.0; review
  its `LICENSE` and `LICENSE_GEMMA.txt` before downloading or using a checkpoint
  or exposing the model service to third parties. AlphaApollo's thin server
  entry point uses the upstream policy loader and `WebsocketPolicyServer`,
  adding only GPU preflight and handshake provenance. Its Python 3.11/JAX/CUDA
  dependencies install into a separate virtual environment. See
  `examples/robotics/README.md` for setup and launch commands.
  Model checkpoints and tokenizer assets are downloaded into OpenPI's cache on
  first use and are not vendored here. The server-only path does not initialize
  OpenPI's nested ALOHA or LIBERO evaluator submodules.

## Other pinned runtimes

- `verl/` pins the learning runtime used by AlphaApollo's training adapters.

## Adapted source

- `pi/` contains the MIT license for `earendil-works/pi`. AlphaApollo's
  `common/execution/tools/truncate.py` and
  `common/execution/tools/output_accumulator.py` adapt Pi's coding-agent
  tail-truncation and streaming accumulation behavior to Python; no Pi runtime
  dependency is vendored.

## VLA evaluation harness for RoboCasa

`vla-evaluation-harness` is pinned at
`5cf77e86884d3efa2a398c55343338dd6701c748` from
https://github.com/allenai/vla-evaluation-harness. Initialize it with
`git submodule update --init third_party/vla-evaluation-harness`.
RoboCasa reuses its benchmark and Dockerfile, with simulator sources installed
inside the image. Keep the submodule clean; AlphaApollo protocol adaptation
lives outside it. Existing benchmark submodules keep their original pins.
See [integration boundaries](../docs/environments/robotics-harness.md).
