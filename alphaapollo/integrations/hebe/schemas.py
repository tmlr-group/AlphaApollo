"""Hebe-owned learning schemas selected only by the explicit integration profile."""

from alphahebe.integrations.apollo.adapters.schemas import SCHEMA_MODELS

from alphaapollo._schema_export import SchemaOwner


def schema_owners() -> tuple[SchemaOwner, ...]:
    return (SchemaOwner("alphahebe.integrations.apollo.adapters", SCHEMA_MODELS),)
