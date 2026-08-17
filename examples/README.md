# Examples

Grouped by who runs them, not by file type.

## `aime/`

The AIME reasoning and evaluation path: build a prepared dataset, run a Workflow
over it, score it out of band. This is the path the repository's own tests
exercise and the one to start from.

```bash
python -m pip install -e ".[data]"
bash examples/aime/run_aime26_vanilla.sh
```

Each `run_aime26_*.sh` sources `aime/_aime26_common.sh`, which is the single
place that pins the repository root, the proxy handling for a local endpoint,
and the prepared build (`MathArena/aime_2026` as `aime2026_30`) the three
configs expect. The scripts may be run from any directory.

Three variants differ in what the solver may use, and in the solver role prompts
that tell it so. A grant alone does not: measured on a live 27B server over
three AIME 2026 problems, `aime26_cli.yaml` offered `bash` on every solver turn
and the model made zero calls, because no packaged role prompt named a tool.

| Config | Tools | Solver prompts |
| --- | --- | --- |
| `aime26_vanilla.yaml` | none | `roles.*` |
| `aime26_tool.yaml` | internal `<python_code>` | `roles.python_code_*` |
| `aime26_cli.yaml` | `bash`, via standard tool calls | `roles.bash_*` |

The topology is one preset shape in all three. Vanilla keeps the packaged
prompts unchanged so it stays the baseline the tool arms are measured against.

`configs/external_*.yaml` are single-problem smoke recipes for the external agent
runtimes (Claude Code, Codex, and a fake stand-in). They reuse one AIME problem
from `data/aime2024_smoke1/` as their fixture, which is why they live here.

## `_unowned/`

Material with no owner in this repository right now. It is kept because
documentation still points at it, not because it is maintained: nothing here is
covered by a test, and none of it has been run against the current code.

Treat a file here as a starting point that needs verification, not as a working
example. If you own one of these areas, move it back out under a real name and
add a test that runs it.

| Path | Referenced by | Likely owner |
| --- | --- | --- |
| `configs/environments/alfworld_textworld.yaml` | `docs/environments/alfworld.md`, and `tests/research/test_alfworld_webshop_registration.py` for its data root only | AlfWorld environment |
| `configs/environments/sokoban.yaml` | `docs/environments/sokoban.md` | Sokoban environment |
| `configs/environments/webshop_local.yaml` | `docs/environments/webshop.md` | WebShop environment |
| `configs/environments/search.yaml` | `docs/environments/search.md` | Search environment |
| `data_preprocess/preprocess_search_r1_dataset.py` | `docs/environments/search.md` | Search environment |
| `search/retriever/` | `docs/environments/search.md` | Search environment |

`data_preprocess/` here is unrelated to the `alphaapollo.data_preprocess`
package: it is one Search-R1 specific script that predates it.
