"""Preserve the public LIBERO imports while each operation has one owner."""

import pytest

from alphaapollo.common.execution.robotics.backends import libero
from alphaapollo.common.execution.robotics.backends.libero import adapter, validation


@pytest.mark.parametrize("name", ["validate", "validate_libero_task"])
def test_validation_exports_are_the_canonical_implementation(name):
    assert getattr(libero, name) is getattr(adapter, name) is getattr(validation, name)


def test_backend_and_conformance_error_keep_their_public_class_identity():
    assert libero.LiberoBackend is adapter.LiberoBackend
    assert libero.LiberoConformanceError is adapter.LiberoConformanceError
    assert libero.LiberoBackend.__module__ == adapter.__name__
    assert libero.LiberoConformanceError.__module__ == adapter.__name__
