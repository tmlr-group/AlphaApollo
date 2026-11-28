# AIME 2026 scored runs

Launchers for scored AIME 2026 runs. Each script first prepares the
`MathArena/aime_2026` dataset under `data/` (needs the `data` extra, which
installs AlphaDiana) and then runs `python -m alphaapollo.workflows.main`.

| Script | Solver |
| --- | --- |
| `run_aime26_vanilla.sh` | No tools |
| `run_aime26_tool.sh` | `<python_code>` text tool |
| `run_aime26_cli.sh` | Native `bash` tool (endpoint must support tool calls) |

Set `ALPHAAPOLLO_BASE_URL` and `ALPHAAPOLLO_MODEL` for your OpenAI-compatible
endpoint (and `ALPHAAPOLLO_API_KEY` if it requires a key), then start with one task:

```bash
bash examples/math/aime/run_aime26_vanilla.sh --set execution.limit=1 --workdir "$(mktemp -d)/aime"
```

`configs/` holds the run configs (including external-agent smoke configs) and
`optimization/` a prompt-search recipe. See
[AIME 2026 scored runs](../../../alphaapollo/workflows/README.md#aime-2026-scored-runs)
for the full description.
