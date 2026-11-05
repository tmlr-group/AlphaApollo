# AlphaApollo environment installation

`install/` is the repository-level namespace for domain-owned runtime
environments. `setup.sh` owns the developer-environment installer (the historical root
`install/setup.sh` delegates to it). `install.sh` selects a native domain. Robotics follows the
evaluation-harness boundary: its installer builds a benchmark-specific image
and does not install simulator dependencies on the host.

```text
install/
├── install.sh                 # domain dispatcher
└── robotics/                  # first domain-owned implementation
    ├── install.sh
    └── verify.py
```

Install the currently supported Robotics environment with:

```bash
bash install/install.sh robotics \
  --env libero \
  --root /absolute/path/to/robotics-runtime
```

The explicit `--env` value selects `libero` or `liberopro`; the latter also
requires `--assets` with the verified published asset snapshot. Each target has
its own image because both simulators own the `libero` Python namespace. The
image verifier checks source, import and dependency pins; a reset/observe/step
smoke remains a separate readiness check on the target GPU host.
The current LIBERO-Pro asset import uses a Podman build-only read-only volume;
standard LIBERO also supports `--engine docker`.

Future domains use the same repository-level interface and add their own
directory only when they have an implemented, tested environment:

```text
bash install/install.sh math ...
bash install/install.sh bio ...
bash install/install.sh learning ...
```

Those commands are extension examples, not implemented targets. See
[`docs/guides/environments/robotics.md`](../docs/guides/environments/robotics.md) for the
Robotics prerequisites and clean-install procedure.

## RoboCasa

Use `bash install/robotics-robocasa/install.sh --root "$ROBOTICS_ROOT"`
for the isolated RoboCasa harness image. See
[the shared harness guide](../docs/guides/environments/robotics-harness.md).
