# Third-party dependencies

This clean foundation vendors no third-party runtime. Owning groups may add a
pinned dependency or submodule through a reviewed migration PR with licensing,
version, installation, and regression evidence.

## Adapted source

- `pi/` contains the MIT license for `earendil-works/pi`. AlphaApollo's
  `common/execution/tools/truncate.py` and
  `common/execution/tools/output_accumulator.py` adapt Pi's coding-agent
  tail-truncation and streaming accumulation behavior to Python; no Pi runtime
  dependency is vendored.
