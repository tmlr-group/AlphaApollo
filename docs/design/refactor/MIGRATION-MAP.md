# Source-to-Target Migration Map

`OPEN` rows block implementation until an owner approves them.

| Area | Source ref/path | Proposed target | Move | Leave behind | Adapter/test | Owner | Status |
|---|---|---|---|---|---|---|---|
| Environment contract | v2 `cb17ca2:alphaapollo/core/environments/informal_math_{training,evolving}/core.py` | `alphaapollo/common/environment` | `Env`, `EnvStepOutput`, `init/step/close` | manager, prompt, reward, memory, DataProto | standalone contract tests; product owners adapt during port | Jinbo / Group 0 | implemented; human review pending |
| API generation | main `a3567d8:alphaapollo/core/generation/api_generation.py::APIAgent`; `alphaapollo/reasoning/session_llm.py::OpenAISessionLLM` | `alphaapollo/common/generation` | OpenAI-compatible transport, retry/timeout, response validation | observation formatting, reasoning prompts, thinking policy, rollout/GPU | backend/request-shape tests; owners add facades during port | Jinbo / Group 0 | implemented; human review pending |
| Tools | main/Phase `alphaapollo/core/tools`, `alphaapollo/tools`, `alphaapollo/execution/tool_registry.py` | owner review required | Tool spec/handler/registry primitives | verifier/reasoning/environment policy | legacy adapters + registry tests | OPEN | blocked |
| Sandbox/workspace | main/Phase `alphaapollo/execution` and benchmark envs | owner review required | lifecycle, isolation, snapshot/fork/restore | Solver policy, benchmark policy | backend adapter + lifecycle tests | OPEN | blocked |
| Trajectory | main/Phase `alphaapollo/trajectory`, ArtifactStore | owner review required | JSONL events, artifact/ref persistence | PPO/DataProto/reward policy | Learning adapter remains external | OPEN | blocked |
| Schema | main `a3567d8:alphaapollo/schema` plus owner-approved Phase deltas | candidate `alphaapollo/schema`, subject to RFC D2 | minimum compatible persistent/cross-line records only after D2 | runtime convenience records and policy | historical compatibility + schema drift/round-trip tests | OPEN contract-specific owner | blocked on D2 |
| Reasoning | main/Phase `alphaapollo/reasoning`, `verifiers`, `session` | `alphaapollo/reasoning` | Solver/Verifier semantics and loop policy | execution substrate and Learning runtime | Common protocols + single-branch E2E | Reasoning group | planned |
| Learning | v2 runtime plus main trainer/reward model | `alphaapollo/learning` | DataProto, GPU rollout, reward, advantage, trainer | semantic reasoning policy | trajectory-to-DataProto adapter | Learning group | planned |
| Evolving | v2/main evolving code | `alphaapollo/evolving` | memory, skills, evolving loop/agent policy | Common primitives | Common adapters + evolving smoke | Evolving group | planned |

Phase 03–05 code is reusable source material, not proof that every component or
evaluation gate should be preserved unchanged.
