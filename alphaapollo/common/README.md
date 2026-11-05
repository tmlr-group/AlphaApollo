# Historical import compatibility

This package contains forwarding modules for published Apollo import paths.
Implementations and package resources now belong to their domain, `tool_execution`,
`reasoning`, `prompts`, or `records`. Do not add implementation here.

See [the ownership map](../../docs/architecture/layout.md) and the explicit
[module disposition register](../../docs/migrations/652-module-disposition.json).
Canonical and legacy imports share objects; no duplicate registries or classes
are created. Tool identifiers and historical serialized identities are unchanged.
