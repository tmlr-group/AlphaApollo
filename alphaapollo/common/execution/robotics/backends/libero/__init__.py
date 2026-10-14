"""Official OpenPI LIBERO and LIBERO-Pro execution."""

from dataclasses import dataclass

from alphaapollo.common.execution.robotics.backends.libero.adapter import (
    ACTION_DIM,
    ACTION_FORMAT,
    PROTOCOL,
    LiberoBackend,
    LiberoConformanceError,
    load,
    validate,
    validate_libero_task,
)
from alphaapollo.common.execution.robotics.backends.libero.runtime import (
    LIBERO_SUITES,
    LIBEROPRO_SUITES,
)


@dataclass(frozen=True)
class LiberoDistribution:
    """Compatibility description of one prepared LIBERO benchmark family."""

    benchmark: str
    import_root: str
    distribution: str | None
    suites: tuple[str, ...]


LIBERO_DISTRIBUTIONS = (
    LiberoDistribution(
        benchmark="libero",
        import_root="libero.libero",
        distribution=None,
        suites=LIBERO_SUITES,
    ),
    LiberoDistribution(
        benchmark="liberopro",
        import_root="libero.libero",
        distribution=None,
        suites=LIBEROPRO_SUITES,
    ),
)

__all__ = [
    "ACTION_DIM",
    "ACTION_FORMAT",
    "LIBERO_DISTRIBUTIONS",
    "LIBERO_SUITES",
    "PROTOCOL",
    "LiberoBackend",
    "LiberoConformanceError",
    "LiberoDistribution",
    "load",
    "validate",
    "validate_libero_task",
]
