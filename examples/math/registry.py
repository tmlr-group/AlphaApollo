"""Register the Math Verifiers owned by runnable examples and benchmark adapters."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from alphaapollo.reasoning.verification import (
    Verifier,
    available_custom_verifiers,
    get_custom_verifier_factory,
    register_custom_verifier,
)

MathVerifierFactory = Callable[[Mapping[str, Any]], Verifier]


def _steiner(config: Mapping[str, Any]) -> Verifier:
    from examples.math.steiner.verifier import create_verifier

    return create_verifier(dict(config))


def _robot_routing(config: Mapping[str, Any]) -> Verifier:
    from examples.math.robot_routing.verifier import create_verifier

    return create_verifier(dict(config))


def _non_obtuse_mesh(config: Mapping[str, Any]) -> Verifier:
    from examples.math.non_obtuse_mesh.verifier import create_verifier

    return create_verifier(dict(config))


def _jobshop(config: Mapping[str, Any]) -> Verifier:
    from examples.math.jobshop.verifier import create_verifier

    return create_verifier(dict(config))


def _horizon_math(config: Mapping[str, Any]) -> Verifier:
    from examples.math.horizon_math.verifier import create_verifier

    return create_verifier(dict(config))


def _cgal_remeshing(config: Mapping[str, Any]) -> Verifier:
    from examples.math.cgal_remeshing.verifier import create_verifier

    return create_verifier(dict(config))


def _ale_bench(config: Mapping[str, Any]) -> Verifier:
    from examples.math.ale_bench.unified_verifier import create_verifier

    return create_verifier(dict(config))


def _matlab_topology(config: Mapping[str, Any]) -> Verifier:
    from examples.math.matlab_topology.verifier import create_verifier

    return create_verifier(dict(config))


def _ale_bench_feedback(config: Mapping[str, Any]) -> Verifier:
    from examples.math.ale_bench.unified_verifier import create_verifier

    raw = dict(config)
    configured = raw.setdefault("mode", "iterative")
    if configured != "iterative":
        raise ValueError("legacy math.ale_bench_feedback requires mode 'iterative'")
    return create_verifier(raw)


def _algotune(config: Mapping[str, Any]) -> Verifier:
    from examples.math.algotune.verifier import create_verifier

    return create_verifier(dict(config))


def _sage_spectral(config: Mapping[str, Any]) -> Verifier:
    from examples.math.sage_spectral.verifier import create_verifier

    return create_verifier(dict(config))


def _knot_simplification(config: Mapping[str, Any]) -> Verifier:
    from examples.math.knot_simplification.verifier import create_verifier

    return create_verifier(dict(config))


MATH_VERIFIERS: dict[str, MathVerifierFactory] = {
    "math.steiner": _steiner,
    "math.robot_routing": _robot_routing,
    "math.non_obtuse_mesh": _non_obtuse_mesh,
    "math.jobshop": _jobshop,
    "math.horizon_math": _horizon_math,
    "math.ale_bench": _ale_bench,
    "math.ale_bench_feedback": _ale_bench_feedback,
    "math.algotune": _algotune,
    "math.cgal_remeshing": _cgal_remeshing,
    "math.matlab_topology": _matlab_topology,
    "math.sage_spectral": _sage_spectral,
    "math.knot_simplification": _knot_simplification,
}


def register_math_verifiers() -> None:
    """Register every Math implementation without masking a conflicting owner."""

    available = set(available_custom_verifiers())
    for name, factory in MATH_VERIFIERS.items():
        if name not in available:
            register_custom_verifier(name, factory)
            continue
        if get_custom_verifier_factory(name) is not factory:
            raise ValueError(f"custom Verifier {name!r} is registered by another factory")
