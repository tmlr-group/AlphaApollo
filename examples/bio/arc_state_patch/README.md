# arc-state 0.11.1 batch-manifest patch

This directory contains the reviewed third-party runtime patch used for
STATE parity. It modifies the pinned `arc-state` CLI at the shared
batch-construction boundary:

- `state tx predict --write-batch-manifest <path>` records the exact ordered
  target/control obs-name pairing, native batch indices, batch boundaries,
  `cell_set_len`, and `X`/`X_hvg` input type consumed by each actual
  `cell_load` test-dataloader iteration.
- `state tx infer --batch-manifest <path>` consumes that manifest and replays
  the identical pairing, ordering, batch covariates, model construction, and
  native output representation without sampling controls.

The patch does NOT add a second `PerturbationDataModule`, TOML generator,
control sampler, predictor stack, or sandbox profile.

## Files

- `state/_cli/_tx/_predict.py` — patched predict command.
- `state/_cli/_tx/_infer.py` — patched infer command.

## How it is applied

Both VC image builds stage `arc_state_patch/state/` into the build context and copy
it over the pinned `arc-state` site-packages directory, so the two patched files
replace the upstream 0.11.1 originals:

| Builder | Containerfile | Patched site-packages path |
| --- | --- | --- |
| `examples/bio/build_vc_image.sh` | `examples/bio/Containerfile.vc` | `/opt/arc-state/lib/python3.12/site-packages/state/` |
| `examples/bio/build_vc_image_a100.sh` | `examples/bio/Containerfile.vc.a100` | `/root/.local/share/uv/tools/arc-state/lib/python3.13/site-packages/state/` |

## Validation evidence

On an A100 host, fewshot/k562, the canonical receipt-backed sandbox ran one native
`tx predict` and three Apollo `tx infer --batch-manifest` replays. All three
1,500 x 2,000 predicted matrices were element-exact after one-to-one row and
ordered-gene identity validation (`max_abs_error = MAE = RMSE = 0`). The
retained report also records the actual image digest, input/output hashes,
commands, runtime versions, and sandbox receipt.
