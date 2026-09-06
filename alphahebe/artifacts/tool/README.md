# Tool artifacts

This directory reserves the owner for independently versioned tool artifacts.
Add Python contracts here only after AlphaHebe can identify a tool version, express a
typed proposal, and require a provider to validate and materialize it. AlphaApollo tool
grants or callable schemas alone do not satisfy that lifecycle.

The intended shape is `model.py`, `proposal.py`, and `materialize.py`, matching the
supported prompt artifact. Until those contracts exist, this directory deliberately
defines no Python API.
