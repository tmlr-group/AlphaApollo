# Upstream provenance

This ALFWorld environment is adapted from `langfengQ/verl-agent` master commit
`20bd331bdbc9026a5668e11362178e10ab7400c8`:

- `agent_system/environments/env_package/alfworld/envs.py`
- `agent_system/environments/env_package/alfworld/projection.py`
- `agent_system/environments/env_manager.py`
- `agent_system/environments/prompts/alfworld.py`

AlphaApollo keeps the TextWorld action, prompt, grouped-seed, and Ray-worker
semantics while using the published `alfworld==0.4.2` package instead of the
upstream vendored ALFWorld source tree. The `verl-agent` integration and
AlphaApollo adapter are Apache-2.0 licensed; the installed ALFWorld package and
downloaded game data retain their own upstream licenses.
