# RoboCasa task catalog

`robocasa365_target50.jsonl` contains the 50 official task identities and
registry horizons. It does not store sampled scenes or instructions.
Its `.meta.json` sidecar binds protocol version 3, pinned revisions and content
digest. See [UPSTREAM.md](../UPSTREAM.md) for source verification and regeneration.

Legacy scene snapshots must be regenerated, then their prepared builds rebuilt
with builder version 5. A runtime scene sweep is no longer required.
