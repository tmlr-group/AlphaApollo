# Historical data preparation imports

Formal data preparation and dataset contracts are owned by the installed Diana
provider; preference/reference-cache preparation belongs to Hebe. This tree
retains explicit module and command compatibility for existing callers.

Current Apollo composition uses `alphaapollo.integrations.diana.datasets` or
Diana's public APIs. Packaged robotics catalogs and PerturbHD schemas have one
Diana owner; the legacy robotics snapshot package resolves that installed owner.
No benchmark catalog or provider schema is duplicated here.

Set `ALPHACORE_ROBOTICS_SOURCES` explicitly when an optional native preparer needs
a pinned checkout. `ALPHAAPOLLO_ROBOTICS_SOURCES` remains a legacy fallback. An
Apollo simulator source path does not automatically establish the Diana provider's
source identity. Existing pins remain unchanged pending separate verified consumer
migration.

See the [disposition register](../../docs/migrations/652-module-disposition.json)
and the [historical capability map](../../docs/archive/compatibility/data_preprocess.md).
