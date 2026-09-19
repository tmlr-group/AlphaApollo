# AlphaApollo environment installation

`requirements/` is the repository-level namespace for domain-owned runtime
environments. The root installer only selects a domain; each domain owns its
dependency manifest, lockfile, installation order, and verification.

```text
requirements/
├── install.sh                 # domain dispatcher
└── robotics/                  # first domain-owned implementation
    ├── install.sh
    ├── pyproject.toml
    ├── uv.lock
    └── verify.py
```

Install the currently supported Robotics environment with:

```bash
bash requirements/install.sh robotics --env libero
```

The explicit `--env` value selects a simulator/runtime compatibility target,
not a dataset. Any other value, `all` included, is unsupported until its dependency and
rendering stacks pass independent clean-install and reset/observe/step
checks.

Future domains use the same repository-level interface and add their own
directory only when they have an implemented, tested environment:

```text
bash requirements/install.sh math ...
bash requirements/install.sh bio ...
bash requirements/install.sh learning ...
```

Those commands are extension examples, not implemented targets. See
[`docs/environments/robotics.md`](../docs/environments/robotics.md) for the
Robotics prerequisites and clean-install procedure.

## RoboCasa

Use `bash requirements/robotics-robocasa/install.sh --root "$ROBOTICS_ROOT"`
for the isolated RoboCasa harness image. Existing `robotics` installation
targets remain unchanged. See [the RoboCasa guide](../docs/environments/robotics-harness.md).
