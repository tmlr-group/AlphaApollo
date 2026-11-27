# Installation Scripts

Scripts under `install/` set up host environments and optional domain containers.

## Core environment

Use `install/setup.sh` with an approved Alpha wheelhouse (or `--alpha-wheel`) to create a local virtual environment and install AlphaApollo with the desired extras. By default it verifies the resulting environment with `pip check` and a base API import check.

```bash
bash install/setup.sh \
  --alpha-wheelhouse /path/to/approved/wheels \
  --venv .venv \
  --extras dev-light
```

See [docs/INSTALL.md](../docs/INSTALL.md) for supported Python versions, approved package combinations, offline wheelhouses, and validation commands.

## Bio source environment

Use `install/bio/install_from_source.sh` on Linux x86-64 (Python 3.11) to build and install the pinned Bio validation environment from local AlphaCore and AlphaDiana checkouts, along with the locked Node.js and Pi packages under `install/bio/`.

```bash
bash install/bio/install_from_source.sh \
  "$CORE_REPO_DIR" "$DIANA_REPO_DIR" /path/to/bio-venv
```

See [examples/bio/README.md](../examples/bio/README.md) for prerequisites, pinned revisions (`install/bio/source-revisions.env`), and offline validation commands.

## Robotics environments

RoboDojo is the primary robotics target and keeps the AlphaApollo client (`robodojo-client`), simulator worker, and policy server in separate environments. See [docs/domains/robotics/README.md](../docs/domains/robotics/README.md) for RoboDojo setup.

For optional development robotics benchmarks (LIBERO, LIBERO-Pro, RoboCasa365, and VLABench), `install/install.sh robotics` dispatches to `install/robotics/install.sh` to build a benchmark-specific container image without installing simulator dependencies on the host:

```bash
bash install/install.sh robotics \
  --env <libero|liberopro|robocasa|vlabench> \
  --root /absolute/path/to/robotics-runtime
```

Notes:
- `--env robocasa365` is accepted as an alias for `robocasa`.
- `--assets <path>` is required for `liberopro` and optional for `robocasa` (Podman builds only).
- `install/robotics-robocasa/install.sh` is a compatibility wrapper forwarding to `install/robotics/install.sh --env robocasa`.
- Image verification scripts live under `install/robotics/verify.py`, `install/robotics-robocasa/verify.py`, and `install/robotics-vlabench/verify.py`; they check pinned sources and imports inside the built image and do not replace GPU episode smoke tests.
