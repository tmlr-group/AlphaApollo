# Upstream provenance

This Search environment is adapted from `langfengQ/verl-agent` master commit
`20bd331bdbc9026a5668e11362178e10ab7400c8`:

- `agent_system/environments/env_package/search/`
- `agent_system/environments/env_manager.py`
- `agent_system/environments/prompts/search.py`

AlphaApollo keeps the same action/reward protocol and HTTP retrieval schema,
while replacing the vendored `skyrl_gym` layer with a package-local threaded
client that follows AlphaApollo's environment interfaces. The upstream project
is licensed under Apache-2.0; exact-match reward normalization retains its
upstream Apache-2.0 attribution.
