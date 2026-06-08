"""EventRegistry suite — SCHEMA-03 (lifecycle hook-registry behavior, D-08).

Covers the §5.8 registry contract — register / list-in-registration-order /
reject-unknown / instance-isolation (the D-08 rationale: no module-global state):

  (a) test_register_then_handlers_for       : one handler round-trips
  (b) test_handlers_for_preserves_order     : two handlers return in registration order
  (c) test_handlers_for_empty_returns_list  : an event with no handlers -> []
  (d) test_handlers_for_returns_fresh_copy  : mutating the returned list cannot
                                              corrupt the registry's internal list
  (e) test_register_unknown_event_raises    : a non-LifecycleEvent raises ValueError (fail loud)
  (f) test_instance_isolation               : handlers on registry A are invisible on registry B (D-08)

No GPU / network / file I/O. Pure-Python. Run:  pytest tests/schema/test_registry.py -q
"""

from __future__ import annotations

import pytest

from alphaapollo.schema.events import EventRegistry, LifecycleEvent


def _noop(event, ctx):  # minimal valid handler signature (event, ctx) -> None
    return None


def test_register_then_handlers_for():
    """register(event, handler) then handlers_for(event) returns [handler]."""
    reg = EventRegistry()
    reg.register(LifecycleEvent.RUN_START, _noop)
    assert reg.handlers_for(LifecycleEvent.RUN_START) == [_noop]


def test_handlers_for_preserves_order():
    """Two handlers for one event are returned in registration order (ordered ==)."""
    reg = EventRegistry()

    def first(event, ctx):
        return None

    def second(event, ctx):
        return None

    reg.register(LifecycleEvent.VERIFIER_RESULT, first)
    reg.register(LifecycleEvent.VERIFIER_RESULT, second)

    handlers = reg.handlers_for(LifecycleEvent.VERIFIER_RESULT)
    # frozenset membership AND ordered equality (TESTING.md set/order idiom).
    assert frozenset(handlers) == frozenset([first, second])
    assert handlers == [first, second]


def test_handlers_for_empty_returns_list():
    """An event with no registered handlers returns an empty list, not KeyError."""
    reg = EventRegistry()
    assert reg.handlers_for(LifecycleEvent.SOLUTION_FINALIZE) == []


def test_handlers_for_returns_fresh_copy():
    """The returned list is a copy — mutating it must not corrupt the registry."""
    reg = EventRegistry()
    reg.register(LifecycleEvent.RUN_START, _noop)
    returned = reg.handlers_for(LifecycleEvent.RUN_START)
    returned.append(lambda e, c: None)
    # The registry's own list is unchanged.
    assert reg.handlers_for(LifecycleEvent.RUN_START) == [_noop]


def test_register_unknown_event_raises():
    """register() on a value that is not a LifecycleEvent fails loud (ValueError)."""
    reg = EventRegistry()
    with pytest.raises(ValueError):
        reg.register("not_a_lifecycle_event", _noop)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        reg.register("session_open", _noop)  # raw str, not the enum member


def test_instance_isolation():
    """Two EventRegistry instances share no state (D-08: no module-global registry)."""
    reg_a = EventRegistry()
    reg_b = EventRegistry()
    reg_a.register(LifecycleEvent.BRANCH_FORK, _noop)
    assert reg_a.handlers_for(LifecycleEvent.BRANCH_FORK) == [_noop]
    # B never saw the registration on A.
    assert reg_b.handlers_for(LifecycleEvent.BRANCH_FORK) == []


if __name__ == "__main__":
    import pytest as _pt

    raise SystemExit(_pt.main([__file__, "-q", "-p", "no:cacheprovider"]))
