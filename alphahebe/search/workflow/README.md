# Workflow search runtime

This directory reserves the owner for behavior shared specifically by multiple Workflow
search methods. AFlow remains in `alphahebe.methods.aflow` because it is a search method,
not the Workflow runtime. It currently needs only the artifact-neutral
`alphahebe.search.trials` contract and provider-owned Workflow materialization.

Add Python modules here only when Workflow-specific scheduling, sampling, or state is
shared across methods and cannot remain artifact-neutral. Until then, this directory
deliberately defines no Python API.
