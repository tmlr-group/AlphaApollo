# Third-party dependencies

Third-party source dependencies are pinned and reviewed at the repository
boundary. Do not modify code inside a submodule; update its recorded revision in
a dedicated dependency change with licensing and regression evidence.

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

## VLA evaluation harness

`vla-evaluation-harness` is pinned at
`5cf77e86884d3efa2a398c55343338dd6701c748` from
https://github.com/allenai/vla-evaluation-harness. Initialize it with
`git submodule update --init third_party/vla-evaluation-harness`.
RoboDojo is the primary robotics benchmark target; non-RoboDojo development
simulators on `main` also reuse its benchmark adapters and Dockerfiles, with
pinned simulator sources installed inside isolated images (for example,
conflicting simulator packages that share a Python import namespace run in
separate images). Host-side dataset preparation reads packaged task catalogs
rather than simulator submodules. Keep the harness submodule clean; AlphaApollo
protocol adaptation lives outside it.
See [docs/domains/robotics/README.md](../docs/domains/robotics/README.md) and [examples/robotics/ROBODOJO.md](../examples/robotics/ROBODOJO.md).
