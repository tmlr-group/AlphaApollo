"""Diana-dependent schemas selected only by the explicit integration profile."""

from alphadiana.data_preprocess.bio.perturbhd import SCHEMA_MODELS as PERTURBHD_MODELS

from alphaapollo._schema_export import SchemaOwner
from alphaapollo.common.execution.bio.state_eligibility import (
    SCHEMA_MODELS as STATE_ELIGIBILITY_MODELS,
)


def schema_owners() -> tuple[SchemaOwner, ...]:
    return (
        SchemaOwner("alphaapollo.common.execution.bio", STATE_ELIGIBILITY_MODELS),
        SchemaOwner("alphadiana.data_preprocess.bio.perturbhd", PERTURBHD_MODELS),
    )
