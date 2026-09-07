# Tool search runtime

This directory reserves the owner for behavior shared specifically by multiple tool
search methods. It must not define tool identity or materialization; those contracts
belong in `alphahebe.artifacts.tool` once that artifact lifecycle exists.

Add Python modules here only after a versioned tool artifact exists and at least one
method needs tool-specific search execution. Until then, this directory deliberately
defines no Python API.
