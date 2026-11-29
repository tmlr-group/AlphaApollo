"""Diana-dependent schemas selected only by the explicit integration profile."""

from alphadiana.data_preprocess.bio.perturbhd import SCHEMA_MODELS as PERTURBHD_MODELS
from alphadiana.data_preprocess.bio.state_readout_precheck import SCHEMA_MODELS as PRECHECK_MODELS

from alphaapollo._schema_export import SchemaOwner
from alphaapollo.domains.bio.runtime.state_eligibility import (
    SCHEMA_MODELS as STATE_ELIGIBILITY_MODELS,
)


def schema_owners() -> tuple[SchemaOwner, ...]:
    return (
        SchemaOwner("alphaapollo.domains.bio.runtime", STATE_ELIGIBILITY_MODELS),
        SchemaOwner("alphadiana.data_preprocess.bio.perturbhd", PERTURBHD_MODELS),
        SchemaOwner("alphadiana.data_preprocess.bio", PRECHECK_MODELS),
    )
