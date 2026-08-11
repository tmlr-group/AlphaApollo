# Upstream provenance

This Sokoban environment is adapted from `langfengQ/verl-agent` master commit
`20bd331bdbc9026a5668e11362178e10ab7400c8`:

- `agent_system/environments/env_package/sokoban/`
- `agent_system/environments/env_manager.py`
- `agent_system/environments/prompts/sokoban.py`

AlphaApollo preserves grouped seeds, action IDs, text/image modes, prompt
semantics, and Ray actor isolation. The backend uses the published
`gym-sokoban==0.0.6` package instead of duplicating its implementation. The
upstream project is licensed under Apache-2.0.
