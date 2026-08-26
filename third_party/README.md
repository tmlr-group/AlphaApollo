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

## Adapted source

- `pi/` contains the MIT license for `earendil-works/pi`. AlphaApollo's
  `common/execution/tools/truncate.py` and
  `common/execution/tools/output_accumulator.py` adapt Pi's coding-agent
  tail-truncation and streaming accumulation behavior to Python; no Pi runtime
  dependency is vendored.
