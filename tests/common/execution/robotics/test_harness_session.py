# Copyright 2026 TMLR Group
# Licensed under the Apache License, Version 2.0.

"""Shared session shutdown must work before a subclass has reset a simulator."""

import pytest

from alphaapollo.common.execution.robotics.backends.harness import Session


@pytest.mark.parametrize("owner_callback", [False, True])
def test_close_before_reset_is_idempotent(owner_callback):
    session = Session(factory=lambda: None)
    if owner_callback:
        with session._lock:
            session._executor.submit(session.close).result(timeout=10)
    else:
        session.close()
    session.close()
    with pytest.raises(RuntimeError, match="closed"):
        session.observe()
