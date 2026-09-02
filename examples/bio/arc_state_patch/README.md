# arc-state 0.11.1 batch-manifest patch

This directory contains the reviewed third-party runtime patch used by the
STATE parity work (#395). It modifies the pinned `arc-state` CLI at the shared
batch-construction boundary, exactly as required by #395:

- `state tx predict --write-batch-manifest <path>` records the exact ordered
  target/control obs-name pairing consumed by the official `cell_load` test
  dataloader.
- `state tx infer --batch-manifest <path>` consumes that manifest and replays
  the identical pairing and ordering without sampling controls.

The patch does NOT add a second `PerturbationDataModule`, TOML generator,
control sampler, predictor stack, or sandbox profile.

## Files

- `state/_cli/_tx/_predict.py` ? patched predict command.
- `state/_cli/_tx/_infer.py` ? patched infer command.
- `state-0.11.1-batch-manifest.patch` ? unified diff for review only.

## How it is applied

`examples/bio/Containerfile.vc.a100` copies `arc_state_patch/state/` over the
pinned `arc-state` site-packages directory during the per-checkpoint image
build, so the two patched files replace the upstream 0.11.1 originals:

```text
COPY arc_state_patch/state/ \
  /root/.local/share/uv/tools/arc-state/lib/python3.13/site-packages/state/
```

## Validation evidence

On A100-2, fewshot/k562: native `tx predict` and Apollo `tx infer
--batch-manifest` produced byte-identical 1,500 x 2,000 predicted matrices
after one-to-one row identity alignment (see #395 retained report).
