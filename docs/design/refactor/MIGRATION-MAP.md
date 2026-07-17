# Source-to-Target Migration Map

`OPEN` rows block implementation until an owner approves them.

| Area | Source ref/path | Proposed target | Move | Leave behind | Adapter/test | Owner | Status |
|---|---|---|---|---|---|---|---|
| Environment contract | v2 `cb17ca2:alphaapollo/core/environments/informal_math_{training,evolving}/core.py` | `alphaapollo/common/environment` | `Env`, `EnvStepOutput`, `init/step/close` | manager, prompt, reward, memory, DataProto | standalone contract tests; product owners adapt during port | Jinbo / Group 0 | implemented; human review pending |
| API generation | main `a3567d8:alphaapollo/core/generation/api_generation.py::APIAgent`; `alphaapollo/reasoning/session_llm.py::OpenAISessionLLM` | `alphaapollo/common/generation` | OpenAI-compatible transport, retry/timeout, response validation | observation formatting, reasoning prompts, thinking policy, rollout/GPU | backend/request-shape tests; owners add facades during port | Jinbo / Group 0 | implemented; human review pending |
| Inference capture | v2 `cb17ca2:alphaapollo/core/generation/verl/protocol.py` and vLLM rollout outputs | `alphaapollo/common/generation/capture.py`, `alphaapollo/schema/inference.py`, `alphaapollo/learning/adapters/dataproto.py` | safe immutable manifest, all presented tensor/non-tensor/meta fields, save policy, initial lazy DataProto restore | concrete vLLM/SGLang hook, reward/advantage policy, trainer | safe round-trip, object-array, completeness, raw allowlist tests; Learning adds GPU E2E | Jinbo / Group 0 draft; Learning owns runtime adapter semantics | implemented draft; Learning review pending |
| Tools | main/Phase `alphaapollo/core/tools`, `alphaapollo/tools`, `alphaapollo/execution/tool_registry.py` | owner review required | Tool spec/handler/registry primitives | verifier/reasoning/environment policy | legacy adapters + registry tests | OPEN | blocked |
| Sandbox/workspace | main/Phase `alphaapollo/execution` and benchmark envs | owner review required | lifecycle, isolation, snapshot/fork/restore | Solver policy, benchmark policy | backend adapter + lifecycle tests | OPEN | blocked |
| ArtifactStore | Phase `5fe306d:alphaapollo/execution/artifact_store.py` | `alphaapollo/common/execution/artifact_store.py` | SHA-256 put/ref/get mechanism | retention, remote backend, tool/sandbox policy | tamper/path/write-once tests | Jinbo / Group 0 | implemented; human review pending |
| Trajectory | Phase `5fe306d:alphaapollo/trajectory/store.py` | `alphaapollo/common/trajectory` | JSONL append/read/replay/filter, artifact refs, neutral export | SFT/RL/DataProto/reward field policy | compatibility, replay, filtering, blob tests | Jinbo / Group 0 | implemented; human review pending |
| Schema | main `a3567d8:alphaapollo/schema` plus Phase verifier draft | `alphaapollo/schema` | minimum compatible Problem/Candidate/Tool/Verifier/Artifact/Trajectory/Solution records | runtime convenience records and policy | historical compatibility + JSON Schema drift/round-trip tests | Jinbo / Group 0 draft; semantic owners review fields | implemented; freeze review pending |
| Reasoning | main/Phase `alphaapollo/reasoning`, `verifiers`, `session` | `alphaapollo/reasoning` | Solver/Verifier semantics and loop policy | execution substrate and Learning runtime | Common protocols + single-branch E2E | Reasoning group | planned |
| Learning | v2 runtime plus main trainer/reward model | `alphaapollo/learning` | DataProto runtime, GPU rollout, reward, advantage, trainer | semantic reasoning policy | extend capture-record-to-DataProto adapter | Learning group | restore adapter seeded; runtime planned |
| Evolving | v2/main evolving code | `alphaapollo/evolving` | memory, skills, evolving loop/agent policy | Common primitives | Common adapters + evolving smoke | Evolving group | planned |

Phase 03–05 code is reusable source material, not proof that every component or
evaluation gate should be preserved unchanged.
