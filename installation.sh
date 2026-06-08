#!/usr/bin/env bash
# AlphaApollo v3 installer.
#
# verl is a pinned, read-only git submodule at third_party/verl (verl 0.9.x) — it is
# NOT a PyPI dependency. The submodule MUST be installed editable BEFORE AlphaApollo so
# `import verl` resolves to the submodule, never the unrelated public `verl` on PyPI.
# Canonical steps: INSTALL.md. Pinned SHA: VERSIONS.md. The validated verl-0.9 runtime
# matrix (tensordict / vllm / transformers) is recorded in requirements-verl.txt.
set -e

# 1. Fetch the pinned verl submodule (no-op if cloned with --recurse-submodules).
git submodule update --init --recursive

pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
pip install psutil
pip install flash-attn==2.7.4.post1 --no-build-isolation --use-pep517

# 2. Install the pinned verl submodule editable WITHOUT its transitive deps, so a clean
#    install can never silently pull the public `verl` package from PyPI.
pip install -e third_party/verl --no-deps

# 3. Install AlphaApollo (use ".[vllm]" for the vLLM rollout extra if desired).
pip install -e .

pip install vllm==0.8.5
pip install peft==0.15.2
pip install ray==2.47.1
pip install multiprocess==0.70.16 fire gymnasium gym rdkit colorlog
pip install botocore
