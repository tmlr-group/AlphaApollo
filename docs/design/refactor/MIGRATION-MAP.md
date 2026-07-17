# Source-to-Target Migration Map

`OPEN` rows block implementation until an owner approves them.

| Area | Source ref/path | Proposed target | Move | Leave behind | Adapter/test | Owner | Status |
|---|---|---|---|---|---|---|---|
| Environment contract | v2 `cb17ca2:alphaapollo/core/environments/informal_math_{training,evolving}/core.py` and same files on main | `alphaapollo/common/environment` | `Env`, `EnvStepOutput`, `init/step/close` | manager, prompt, reward, memory, DataProto | legacy re-export + contract/import tests | Jinbo / Group 0 | implemented; human review pending |
| API generation | main `alphaapollo/core/generation/api_generation.py::APIAgent`; `alphaapollo/reasoning/session_llm.py::OpenAISessionLLM` | `alphaapollo/common/generation` | OpenAI-compatible transport, retry/timeout, response validation | observation formatting, reasoning prompts, thinking policy, rollout/GPU | both legacy facades + fixture replay | Jinbo / Group 0 | implemented; human review pending |
| Tools | main/Phase `alphaapollo/core/tools`, `alphaapollo/tools`, `alphaapollo/execution/tool_registry.py` | owner review required | Tool spec/handler/registry primitives | verifier/reasoning/environment policy | legacy adapters + registry tests | OPEN | blocked |
| Sandbox/workspace | main/Phase `alphaapollo/execution` and benchmark envs | owner review required | lifecycle, isolation, snapshot/fork/restore | Solver policy, benchmark policy | backend adapter + lifecycle tests | OPEN | blocked |
| Trajectory | main/Phase `alphaapollo/trajectory`, ArtifactStore | owner review required | JSONL events, artifact/ref persistence | PPO/DataProto/reward policy | Learning adapter remains external | OPEN | blocked |
| Reasoning | main/Phase `alphaapollo/reasoning`, `verifiers`, `session` | `alphaapollo/reasoning` | Solver/Verifier semantics and loop policy | execution substrate and Learning runtime | Common protocols + single-branch E2E | Reasoning group | planned |
| Learning | v2 runtime plus main trainer/reward model | `alphaapollo/learning` | DataProto, GPU rollout, reward, advantage, trainer | semantic reasoning policy | trajectory-to-DataProto adapter | Learning group | planned |
| Evolving | v2/main evolving code | `alphaapollo/evolving` | memory, skills, evolving loop/agent policy | Common primitives | Common adapters + evolving smoke | Evolving group | planned |

Phase 03–05 code is reusable source material, not proof that every component or
evaluation gate should be preserved unchanged.
