"""Preserve the public LIBERO imports while each operation has one owner."""

import importlib

import pytest

from alphaapollo.domains.robotics.runtime import backends
from alphaapollo.domains.robotics.runtime.backends import libero
from alphaapollo.domains.robotics.runtime.backends.libero import adapter, validation


@pytest.mark.parametrize("name", ["validate", "validate_libero_task"])
def test_validation_exports_are_the_canonical_implementation(name):
    assert getattr(libero, name) is getattr(adapter, name) is getattr(validation, name)


def test_backend_and_conformance_error_keep_their_public_class_identity():
    assert backends.LiberoBackend is libero.LiberoBackend is adapter.LiberoBackend
    assert (
        backends.LiberoConformanceError
        is libero.LiberoConformanceError
        is adapter.LiberoConformanceError
    )
    assert (
        backends.validate_libero_task
        is libero.validate_libero_task
        is validation.validate_libero_task
    )
    assert libero.LiberoBackend.__module__ == adapter.__name__
    assert libero.LiberoConformanceError.__module__ == adapter.__name__


@pytest.mark.parametrize(
    "retired",
    [
        "alphaapollo.domains.robotics.runtime.backends.libero.contracts",
        "alphaapollo.domains.robotics.runtime.backends.libero.model_cache",
        "alphaapollo.domains.robotics.runtime.backends.libero.recording",
    ],
)
def test_folded_single_caller_libero_modules_are_retired(retired):
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module(retired)
