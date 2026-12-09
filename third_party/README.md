# Third-party dependencies

Third-party source dependencies are pinned and reviewed at the repository
boundary. Do not modify code inside a submodule; update its recorded revision in
a dedicated dependency change with licensing and regression evidence.

| Submodule | Upstream | Pinned revision |
| --- | --- | --- |
| `openpi/` | Physical Intelligence's OpenPI | `15a9616a00943ada6c20a0f158e3adb39df2ccac` |
| `vla-evaluation-harness/` | https://github.com/allenai/vla-evaluation-harness | `5cf77e86884d3efa2a398c55343338dd6701c748` |

## Official OpenPI

- **License.** The source is Apache-2.0. Review its `LICENSE` and
  `LICENSE_GEMMA.txt` before downloading or using a checkpoint or exposing the
  model service to third parties.
- **Use.** AlphaApollo's thin server entry point uses the upstream policy loader
  and `WebsocketPolicyServer`, adding only GPU preflight and handshake
  provenance.
- **Environment.** Its Python 3.11/JAX/CUDA dependencies install into a
  separate virtual environment. See `examples/robotics/README.md` for setup and
  launch commands.
- **Assets.** Model checkpoints and tokenizer assets are downloaded into
  OpenPI's cache on first use and are not vendored here. The server-only path
  does not initialize OpenPI's nested evaluator submodules.

## VLA evaluation harness

Initialize it with:

```bash
git submodule update --init third_party/vla-evaluation-harness
```

- AlphaApollo uses its RoboDojo benchmark adapter with pinned simulator sources
  installed in an isolated worker environment.
- Host-side dataset preparation reads packaged task catalogs rather than
  simulator submodules.
- Keep the harness submodule clean; AlphaApollo protocol adaptation lives
  outside it.

See [docs/domains/robotics/README.md](../docs/domains/robotics/README.md) and
[docs/domains/robotics/setup.md](../docs/domains/robotics/setup.md).
