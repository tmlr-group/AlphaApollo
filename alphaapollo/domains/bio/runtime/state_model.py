"""Compatibility surface for Core bindings and optional Diana public mappings."""

from typing import TYPE_CHECKING

from alphacore.environments.bio.state_model import (
    StateModelBinding,
    StateModelSpec,
    StateRuntimeBinding,
    load_state_model_binding,
    validate_digest_pinned_image_reference,
    validate_sha256_digest,
)

if TYPE_CHECKING:
    from alphadiana.data_preprocess.bio.state_mapping import (
        StatePublicMapping,
        StatePublicSource,
        StateSplitMembership,
        load_state_public_mapping,
    )

_MAPPING_EXPORTS = {
    "StatePublicMapping",
    "StatePublicSource",
    "StateSplitMembership",
    "load_state_public_mapping",
}


def __getattr__(name):
    if name in _MAPPING_EXPORTS:
        try:
            from alphadiana.data_preprocess.bio import state_mapping
        except ImportError as exc:
            raise ImportError(
                "STATE public mappings require AlphaDiana; install alphaapollo[data]."
            ) from exc
        return getattr(state_mapping, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "StateModelBinding",
    "StateModelSpec",
    "StateRuntimeBinding",
    "StatePublicMapping",
    "StatePublicSource",
    "StateSplitMembership",
    "load_state_model_binding",
    "load_state_public_mapping",
    "validate_digest_pinned_image_reference",
    "validate_sha256_digest",
]
