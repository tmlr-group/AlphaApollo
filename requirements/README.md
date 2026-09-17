# AlphaApollo environment installation

The domain dispatcher delegates all robotics **simulator** setup to the pinned
VLA evaluation harness container manager. There are no separate AlphaApollo
simulator dependency manifests or uv locks.

```bash
export ROBOTICS_ROOT=/your/data/tmp/robotics
bash requirements/install.sh robotics --env libero --engine podman --root "$ROBOTICS_ROOT"
```

Supported targets are `libero`, `liberopro`, `calvin`, `robocasa` (RoboCasa365)
and `robomme`. CALVIN supports build and exec/preparation only; it has no
AlphaApollo remote worker. The historical `robocasa365` installer alias maps to `robocasa`.
The root is required; simulator `--venv`, `--source` and `--skip-verify` options
are retired. Existing virtual environments are not modified or removed.
The Python bootstrap defaults to `python3`; use `--python PATH` to select it.

The wrapper executes the dependency-light
`alphaapollo/common/execution/robotics/containers.py build` CLI directly. Once AlphaApollo is
installed, the same manager is available as
`python -m alphaapollo.common.execution.robotics.containers`, with `build`, `run` and `exec`
subcommands. Rootless Podman is the default; Docker is an explicit alternative.
See [the installation guide](../docs/environments/robotics.md) for prerequisites,
source identity, storage, worker lifecycle and real simulator checks.

The images reuse upstream Dockerfiles with a thin compatibility layer preserving
AlphaApollo's existing simulator pins and Python compatibility. They are not
unchanged upstream images. Building an image does not certify benchmark scores
or establish rendering readiness.

| Path | Responsibility |
| --- | --- |
| `install.sh` | Domain dispatcher |
| `robotics/install.sh` | Container build forwarding and legacy alias validation |
| `robotics/verify.py` | Explicit real LIBERO reset/step inside its image |
| `robotics-robocasa/install.sh` | Compatibility entry for the shared manager |
| `robotics-robocasa/verify.py` | Container source/import check; no scene execution |
| `robotics-robomme/install.sh` | Shared simulator manager or separate MME policy install |
| `robotics-robomme/verify.py` | Explicit real simulator check or policy dependency check |

MME policy and OpenPI model services keep independent Python environments.
They are not installed into simulator images. The MME policy installer remains:

```bash
bash requirements/install.sh robotics --env robomme --component policy \
  --venv "$POLICY_ENV" --python python3.11
```

See [MME policy setup](robotics-robomme/README.md). Other domains are not
implemented by this dispatcher.
