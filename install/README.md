# Installation

`install/setup.sh` creates a local virtual environment, installs AlphaApollo with the selected `pyproject.toml` extras against an approved Alpha wheelhouse (or `--alpha-wheel`), and verifies the resulting environment with `pip check` and a base API import check.

```bash
bash install/setup.sh \
  --alpha-wheelhouse /path/to/approved/wheels \
  --venv .venv \
  --extras dev-light
```

Common extras passed to `--extras`:

- `cli`, `api`, `web`, `dev-light`, `dev`: base CLI, inference API, workbench, and CPU development profiles (see [docs/INSTALL.md](../docs/INSTALL.md)).
- `cli,evaluation,mcp,data-parquet,bio`: Bio host environment (see [examples/bio/README.md](../examples/bio/README.md)).
- `robodojo-client`: RoboDojo host client; simulator worker and OpenPI policy environments stay separate (see [docs/domains/robotics/README.md](../docs/domains/robotics/README.md) and [examples/robotics/ROBODOJO.md](../examples/robotics/ROBODOJO.md)).
- `learning`: separate Python 3.12 Linux training environment (see [docs/INSTALL.md](../docs/INSTALL.md#learning)).

See [docs/INSTALL.md](../docs/INSTALL.md) and [docs/guides/environments/package-combinations.md](../docs/guides/environments/package-combinations.md) for Python version requirements, approved package combinations, offline wheelhouses, and validation commands.
