# Installation helper

The primary installation path is [docs/INSTALL.md](../docs/INSTALL.md). This
directory holds an optional helper, `install/setup.sh`, that creates a virtual
environment, installs AlphaApollo with the selected `pyproject.toml` extras, and
verifies the result with `pip check` and a base API import.

`setup.sh` installs the sibling packages (AlphaCore, AlphaCore CLI/GUI,
AlphaDiana, AlphaHebe) only from local wheels, so a same-named package from a
package index is never used. Build those wheels from source first; include the
CLI/GUI, AlphaDiana (and its `alphadiana-bio` / `alphadiana-robotics` companion
wheels, needed by `dev`, `test` and `robodojo-client`) and AlphaHebe wheels only
when your extras need them:

```bash
pip wheel --no-deps -w wheels \
  "alphacore @ git+https://github.com/tmlr-group/AlphaCore.git" \
  "alphacore-cli @ git+https://github.com/tmlr-group/AlphaCore.git#subdirectory=alphacore/interfaces/cli" \
  "alphacore-gui @ git+https://github.com/tmlr-group/AlphaCore.git#subdirectory=alphacore/interfaces/gui" \
  "alphadiana @ git+https://github.com/tmlr-group/AlphaDiana.git" \
  "alphadiana-bio @ git+https://github.com/tmlr-group/AlphaDiana.git#subdirectory=extensions/bio" \
  "alphadiana-robotics @ git+https://github.com/tmlr-group/AlphaDiana.git#subdirectory=extensions/robotics" \
  "alphahebe @ git+https://github.com/tmlr-group/AlphaHebe.git"

bash install/setup.sh \
  --alpha-wheelhouse "$PWD/wheels" \
  --venv .venv \
  --extras dev-light
```

Pass individual wheels with repeated `--alpha-wheel PATH` instead of
`--alpha-wheelhouse`. An extra that needs a missing sibling wheel fails instead
of falling back to a package index.

Common extras passed to `--extras`:

- `cli`, `api`, `web`, `dev-light`, `dev`: CLI, inference API, Workbench, and CPU development profiles (see [docs/INSTALL.md](../docs/INSTALL.md)).
- `cli,evaluation,mcp,data-parquet,bio`: Bio host environment (see [examples/bio/README.md](../examples/bio/README.md)).
- `robodojo-client`: RoboDojo host client; simulator worker and OpenPI policy environments stay separate (see [docs/domains/robotics/README.md](../docs/domains/robotics/README.md) and [docs/domains/robotics/setup.md](../docs/domains/robotics/setup.md)).
- `learning`: separate Python 3.12 Linux training environment (see [docs/INSTALL.md](../docs/INSTALL.md#learning)).

Other options: `--python PATH` selects the interpreter, `--verify-fast` (with
`dev-light` or a superset) runs the offline development checks, and
`--skip-verify` skips the installation checks.
