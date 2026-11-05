# Historical learning imports and commands

Training, rollout collection and trainer lifecycle are owned by the installed
AlphaHebe provider. This tree retains aliases and legacy Hydra configuration
anchors for existing callers; it contains no trainer implementation.

New composition uses `alphaapollo.integrations.hebe`. The three historical
on-policy/off-policy launchers delegate argument translation to
`integrations.hebe.legacy_cli` while preserving relative configuration anchors.
Provider package resources resolve from Hebe; no adapter schema is copied here.

The [disposition register](../../docs/migrations/652-module-disposition.json)
identifies retained paths. The [historical capability map](../../docs/archive/compatibility/learning.md)
is preserved as evidence, not current module ownership or GPU qualification.
