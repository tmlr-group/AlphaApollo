"""Full-surface entrypoint + data-prep import smoke gate (IMPORT-02).

Covers every AlphaApollo entrypoint + all 9 data-prep modules (~19 total) via
fresh-subprocess ``import`` checks, with an additional ``-m … --help`` arg-parse-depth
check for the real CLI entrypoints. Each module is tested in isolation so a single
failure is legible without masking others.

Closes decisions: D-02 / D-02a / D-02b / IMPORT-02.

Run instructions::

    python tests/poc-scaffold/test_entrypoint_import_smoke_full.py
    pytest tests/poc-scaffold/test_entrypoint_import_smoke_full.py -q

Constraint: must run under the verl conda env — base/alphaapollo envs resolve
alphaapollo to a different fork checkout and will fail on import resolution.

Heavy-dep note (D-02a): main_ppo / main_generation pull ray/vllm/torch/flash-attn
CPU-side; no ray.init, no GPU is touched.  The slower gate is the accepted cost of
the strongest anti-escape.  A generous per-module timeout isolates a single
slow/hung module without failing the whole suite.
"""

from __future__ import annotations

import subprocess
import sys

import pytest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

# ---------------------------------------------------------------------------
# Module surfaces (D-02b — ~19 total)
# ---------------------------------------------------------------------------

DATAPREP_MODULES = [
    "alphaapollo.data_preprocess.prepare_sft_tool",
    "alphaapollo.data_preprocess.prepare_sft_no_tool",
    "alphaapollo.data_preprocess.prepare_evolving_data",
    "alphaapollo.data_preprocess.prepare_custom_data",
    "alphaapollo.data_preprocess.prepare_single_question",
    "alphaapollo.data_preprocess.prepare_merged_validation_data",
    "alphaapollo.data_preprocess.prepare_rl_training_data",
    "alphaapollo.data_preprocess.prepare_rl_validation_data",
    "alphaapollo.data_preprocess.prepare_informal_math_from_local",
]

ENTRYPOINT_MODULES = [
    "alphaapollo.trainer.main_ppo",
    "alphaapollo.trainer.main_generation",
    "alphaapollo.trainer.main_sft",
    "alphaapollo.core.generation.evolving.evolving_main",
    "alphaapollo.core.generation.evolving.evolving_multi_models",
    "alphaapollo.core.generation.api_generation",
]

WORKFLOW_MODULES = [
    "alphaapollo.workflows.rl",
    "alphaapollo.workflows.sft",
    "alphaapollo.workflows.test",
    "alphaapollo.workflows.evo",
]

ALL_IMPORT_MODULES = DATAPREP_MODULES + ENTRYPOINT_MODULES + WORKFLOW_MODULES

# ---------------------------------------------------------------------------
# CLI --help candidates (D-02b depth determination — all 6 entrypoints pass)
#
# Verified by executor under the verl conda env:
#   alphaapollo.trainer.main_ppo           → Hydra --help exits 0, no ray.init/GPU
#   alphaapollo.trainer.main_generation    → argparse --help exits 0
#   alphaapollo.trainer.main_sft           → Hydra --help exits 0
#   alphaapollo.core.generation.evolving.evolving_main        → fire --help exits 0
#   alphaapollo.core.generation.evolving.evolving_multi_models → fire --help exits 0
#   alphaapollo.core.generation.api_generation                 → argparse --help exits 0
#
# Data-prep + workflow-launcher modules execute their fire/argparse entry only
# under __main__; import-only is the correct non-side-effecting depth for them.
# ---------------------------------------------------------------------------

CLI_HELP_MODULES = [
    "alphaapollo.trainer.main_ppo",
    "alphaapollo.trainer.main_generation",
    "alphaapollo.trainer.main_sft",
    "alphaapollo.core.generation.evolving.evolving_main",
    "alphaapollo.core.generation.evolving.evolving_multi_models",
    "alphaapollo.core.generation.api_generation",
]


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("module", ALL_IMPORT_MODULES)
def test_module_import_resolves(module):
    """Module imports clean in a fresh subprocess — no ModuleNotFoundError (D-02/IMPORT-02)."""
    result = subprocess.run(
        [sys.executable, "-c", f"import {module}"],
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 0, f"{module} import failed:\n" + result.stderr


@pytest.mark.parametrize("module", CLI_HELP_MODULES)
def test_cli_entrypoint_argparse_reaches(module):
    """CLI entrypoint reaches arg-parse depth — import + fire/hydra parse, no GPU (D-02a)."""
    result = subprocess.run(
        [sys.executable, "-m", module, "--help"],
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 0, (
        f"{module} --help failed (import or arg-parse error):\n" + result.stderr
    )


if __name__ == "__main__":
    import pytest as _pt
    raise SystemExit(_pt.main([__file__, "-q", "-p", "no:cacheprovider"]))
