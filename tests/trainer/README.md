# `tests/trainer/` — trainer parity & wiring tests

CPU-only, no GPU, no model load. Most tests run with no setup. The **CoDaPO
numeric parity** tests are the exception: they need a local v2 reference checkout.

## Prerequisite: the v2 oracle (`ref/AlphaApollo-v2-dev/`)

`test_codapo_parity.py` validates that the v3 CoDaPO reimplementation
(`alphaapollo/learning/on_policy/algorithms/codapo/core.py`) is **numerically identical** to the original v2
implementation. It does this by loading the v2 `core_algos.py` as an oracle
("ground truth") and asserting element-wise `torch.allclose`.

That oracle lives **outside this repo**, under `ref/AlphaApollo-v2-dev/`. The
`ref/` directory is **gitignored** (v2 is a separate repo; we don't vendor it),
so you must provision it locally — once:

```bash
# Option A — you already have a v2 checkout on this machine: symlink it in
ln -sfn /path/to/AlphaApollo-v2-dev ref/AlphaApollo-v2-dev

# Option B — clone v2 into place
git clone <AlphaApollo-v2-dev repo url> ref/AlphaApollo-v2-dev
```

Expected resolved path:
`ref/AlphaApollo-v2-dev/alphaapollo/core/generation/verl/trainer/ppo/core_algos.py`

## What happens if `ref/` is missing

The parity tests **skip** (they do not hard-error), with the reason:

> `v2 oracle not found at … — CoDaPO parity NOT verified. See tests/trainer/README.md …`

A **skip is not a pass**: it means parity was *not checked*. For the **X1 global
regression gate**, `ref/` must be provisioned so the parity tests actually run —
a skipped parity does not count as green.

## Run

```bash
# all trainer tests
python -m pytest tests/trainer/ -q

# just the CoDaPO parity gate
python -m pytest tests/trainer/test_codapo_parity.py -q
```
