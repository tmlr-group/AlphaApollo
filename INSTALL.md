# Installation

AlphaApollo v3 depends on **verl**, which is vendored as a **pinned, read-only git
submodule** at `third_party/verl` (verl 0.9.x). verl is intentionally **NOT** a PyPI
dependency: a naive `pip install -e .` must never silently pull the unrelated public
`verl` package (0.x) from PyPI, because that breaks behavioral parity and reintroduces
exactly the fork-vs-submodule confusion this migration exists to eliminate.

## Required install order

The submodule must be installed editable **before** AlphaApollo:

```bash
# 1. Clone with submodules (or initialize them after cloning)
git clone --recurse-submodules <alphaapollo-repo-url>
cd apollo-v3-dev
# If you already cloned without --recurse-submodules:
git submodule update --init --recursive

# 2. Install the pinned verl submodule editable, WITHOUT its transitive deps.
#    This makes `import verl` resolve to the pinned submodule, not PyPI.
pip install -e third_party/verl --no-deps

# 3. Install AlphaApollo (and its extras as needed).
pip install -e .
# e.g. with the vLLM rollout extra:
# pip install -e ".[vllm]"
```

The verl-0.9 environment matrix (tensordict, vllm, transformers, ...) is recorded in
`requirements-verl.txt` and the submodule SHA is recorded in `VERSIONS.md`.

## Why this order matters

Step 2 registers `verl` in the environment from the local submodule. Because
AlphaApollo's `pyproject.toml` / `setup.py` declare **no** `verl` PyPI dependency,
step 3 will not attempt to resolve `verl` from PyPI. If you skip step 2, `import verl`
will fail loudly (ModuleNotFoundError) instead of silently importing a wrong, public
verl release.
