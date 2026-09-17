# Third-party dependencies

Upstream sources are pinned and reviewed at the repository boundary. Do not
modify submodule code; dependency changes need explicit revision and regression
evidence.

## Simulator sources in harness images

Simulator setup uses one harness-backed container manager. The seven legacy
simulator gitlinks have been removed. Existing local checkouts may be retained
as operator-owned backups, but they are not runtime mounts or installation
prerequisites. Do not initialize them to provision a new simulator.

Inside an image, `ALPHAAPOLLO_ROBOTICS_SOURCES=/opt/alphaapollo/sources` identifies
the actual Git checkouts. Backend and preparer checks verify these sources and
their import locations. The current compatibility pins are:

| Container source | Revision | Upstream |
| --- | --- | --- |
| `libero` | `8f1084e3132a39270c3a13ebe37270a43ece2a01` | [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) |
| `liberopro` | `13613f0cc90e3869b157d34f7a88e7d6041cd423` | [LIBERO-PRO](https://github.com/Zxy-MLlab/LIBERO-PRO) |
| `calvin` | `fa03f01f19c65920e18cf37398a9ce859274af76` | [CALVIN](https://github.com/mees/calvin) |
| `calvin_env` | `797142c588c21e76717268b7b430958dbd13bf48` | [CALVIN environment](https://github.com/mees/calvin_env) |
| `robocasa` | `921c9a5736a8d0ea5589657898aadcfa55a6a195` | [RoboCasa](https://github.com/robocasa/robocasa) |
| `robosuite` | `5ce6643f3092639d08f7b0f90ed1c6a84f50552c` | [robosuite](https://github.com/ARISE-Initiative/robosuite) |
| `robomme_benchmark` | `856bc3a189d4172f3f47dbee4424d585f8d78db3` | [RoboMME benchmark](https://github.com/RoboMME/robomme_benchmark) |

The corresponding source checkout retains its upstream license files. Code
licenses do not establish licenses for downloaded datasets, scene assets or
model checkpoints. LIBERO and RoboCasa/robosuite code use MIT; consult their
pinned source licenses and the relevant artifact release before reuse.

The manager's `robocasa` environment selects RoboCasa365 with the exact
RoboCasa/robosuite pair above. CALVIN uses an independently pinned `calvin_env`,
rather than changing its parent's older gitlink. CALVIN currently supports
`build` and `exec`/preparation; it has no AlphaApollo remote worker.

Five image recipes do not establish five working simulator installations.
Image build, source/import checks, rendered reset/step and policy evaluation
are separate evidence. See [the container guide](../docs/environments/robotics.md).

## VLA evaluation harness

- Path: `third_party/vla-evaluation-harness`
- Upstream: `https://github.com/allenai/vla-evaluation-harness.git`
- License: Apache-2.0 (`third_party/vla-evaluation-harness/LICENSE`)
- Audited revision: `5cf77e86884d3efa2a398c55343338dd6701c748`

```bash
git submodule update --init third_party/vla-evaluation-harness
bash requirements/install.sh robotics --env libero --root "$ROBOTICS_ROOT"
```

The unchanged harness submodule supplies the Dockerfiles, upstream Direct
launcher and benchmark adapter. The image manager applies a thin compatibility
layer preserving AlphaApollo's source pins and Python requirements; the built
images are not pristine upstream images. Installing the harness Python package
alone does not build simulator images or install assets.

AlphaApollo retains its own planners, tools, episode lifecycle and evidence.
Host evaluators use remote protocol v2 and remain diagnostic. This migration
does not expand formal publication gates. See
[the integration guide](../docs/environments/robotics-harness.md).

## Official OpenPI model runtime

`third_party/openpi` pins Physical Intelligence's OpenPI at
`15a9616a00943ada6c20a0f158e3adb39df2ccac`. Its Python 3.11/JAX/CUDA environment
remains separate from simulator images and the host evaluator. The thin service
uses the upstream policy loader and WebSocket server with GPU preflight and
handshake provenance. See [model setup](../examples/robotics/README.md).

Review its Apache-2.0 `LICENSE`, `LICENSE_GEMMA.txt` and the chosen checkpoint's
terms. Weights and tokenizers are not vendored. Model setup initializes only
the top-level OpenPI source, not its nested ALOHA/LIBERO evaluator submodules.

## Official MME policy runtime

`third_party/robomme_policy_learning` remains an unchanged policy submodule at
`ecf086c3be7c2223167d9bb2f6ef1f0a6e24353b`. Its official frozen lock installs into
a separate policy environment. The simulator source listed above belongs to the
harness image, not this model environment.

See [RoboMME evaluation](../docs/environments/robotics-robomme.md) for source and
checkpoint identities, services and public action/history contracts.

## Other dependencies and adapted source

- `verl/` pins the learning runtime used by AlphaApollo's training adapters.
- `pi/` contains the MIT license for `earendil-works/pi`. AlphaApollo's
  `common/execution/tools/truncate.py` and
  `common/execution/tools/output_accumulator.py` adapt Pi's coding-agent
  tail-truncation and streaming accumulation behavior to Python. No Pi runtime
  dependency is vendored.
