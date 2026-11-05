"""Legacy identities in the separately validated Torch/verl profile."""

from importlib import import_module

import pytest

pytest.importorskip("torch")
pytest.importorskip("verl")


@pytest.mark.parametrize(
    "suffix",
    [
        "on_policy.rollout.compatibility",
        "on_policy.rollout.execution",
        "on_policy.rollout.observability",
        "on_policy.rollout.sequential",
    ],
)
def test_legacy_training_module_is_canonical_owner(suffix):
    assert import_module(f"alphaapollo.learning.{suffix}") is import_module(
        f"alphahebe.integrations.apollo.{suffix}"
    )
