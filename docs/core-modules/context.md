---
sidebar_label: "Agent Context Management"
sidebar_position: 6
---

# Agent Context Management

The `alphaapollo.research.context` module generates per-agent context entry files from a single source of truth — `.agent-context/CONTEXT.md`. Once the generated files are committed, any AI coding assistant (Claude Code, OpenAI Codex, etc.) that opens the project automatically loads the full codebase context at session start, with no manual setup required.

## How It Works

```
.agent-context/CONTEXT.md   ←  single source of truth (manually maintained)
         │
         │  alphaapollo-context generate
         │
         ├──►  CLAUDE.md    (Claude Code — uses @import to load context lazily)
         └──►  AGENTS.md    (OpenAI Codex — context body inlined directly)
```

### Claude Code: `@import` mechanism

`CLAUDE.md` is intentionally minimal. It contains a single `@.agent-context/CONTEXT.md` directive:

```markdown
## Full Project Context

@.agent-context/CONTEXT.md
```

Claude Code expands `@path/to/file` directives inline at session start, loading the full body of `CONTEXT.md` into the context window automatically. This keeps `CLAUDE.md` small (< 30 lines) while delivering the full context.

Reference: https://code.claude.com/docs/en/memory

### OpenAI Codex: inlined body

`AGENTS.md` has no native import mechanism. The `CodexAdapter` inlines the entire body of `CONTEXT.md` (everything after the YAML frontmatter) directly into `AGENTS.md`. The agent receives the full context without needing to open any additional files.

Reference: https://platform.openai.com/docs/codex/agents-md

## Installation

```bash
pip install -e ".[research]"
```

If you ran `bash installation.sh`, the `.pth` workaround is applied automatically. If you installed manually with `pip install -e .` or `pip install -e ".[research]"`, also run:

```bash
# Register the repo root so alphaapollo-context CLI can find alphaapollo.research
python -c "import site; open(site.getsitepackages()[0]+'/alphaapollo-research.pth','w').write('$(pwd)\n')"
```

> **Why is this needed?** `pyproject.toml` maps `package-dir` to `alphaapollo/core/generation` (for the `verl` package), so the editable install does not put `alphaapollo.research` on `sys.path` for installed entry-point scripts. The `.pth` file patches that. Run it once per conda/virtual environment. Alternatively, use `python -m alphaapollo.research.context generate` from the repo root — it works without the `.pth` file.

## Usage

```bash
# Generate entry files for all configured agents
alphaapollo-context generate

# Equivalent via python -m
python -m alphaapollo.research.context generate

# Generate for a specific agent only
alphaapollo-context generate --target claude
alphaapollo-context generate --target codex
```

After generating, commit the output files:

```bash
git add CLAUDE.md AGENTS.md
git commit -m "chore: regenerate agent context files"
```

Any AI assistant that opens the project will then load the context automatically at session start.

## CONTEXT.md Format

`.agent-context/CONTEXT.md` uses a YAML frontmatter block followed by plain Markdown:

```yaml
---
sources:
  - README.md          # source files listed here (informational only)
targets:
  - claude             # which adapters to run
  - codex
---

## Project Overview

...your context content here...
```

| Field | Description |
|-------|-------------|
| `sources` | Informational list of reference files. Not currently read by the generator — used as a human reminder of what the context is derived from. |
| `targets` | Which adapters to run. Currently supported: `claude`, `codex`. |

The Markdown body (everything after the `---` closing line) is what gets inlined into `AGENTS.md` and imported via `@import` in `CLAUDE.md`.

## Maintaining CONTEXT.md

`CONTEXT.md` is manually maintained — it is the single source of truth, not auto-generated from source code. Treat it like a README for AI assistants.

**What to include:**
- Overview of what the project does and its key entry points
- Code structure (directory tree with annotations)
- Key classes and data structures for each module
- How to run the project and tests
- Conventions (language version, linting, config format)

**What to exclude:**
- Work-in-progress notes and personal planning
- Internal team communication
- Anything you would not include in a public README

**When to update:**
- After adding a new module or significant class
- After changing entry points or CLI commands
- After modifying project conventions

After editing `CONTEXT.md`, regenerate and commit:

```bash
alphaapollo-context generate
git add CLAUDE.md AGENTS.md .agent-context/CONTEXT.md
git commit -m "docs: update agent context"
```

## Adding a New Target

To support a new AI assistant, create an adapter class in `alphaapollo/research/context/adapters/`:

```python
# alphaapollo/research/context/adapters/myagent.py
from pathlib import Path

class MyAgentAdapter:
    def __init__(self, root: Path) -> None:
        self._output_path = root / "MYAGENT.md"

    def generate(self, context_body: str, source_content: str) -> None:
        self._output_path.write_text(context_body, encoding="utf-8")
```

Then register it in `alphaapollo/research/context/core.py` by adding an entry to the adapter registry, and add `myagent` to the `targets` list in `.agent-context/CONTEXT.md`.

## Key Classes

| Class | File | Description |
|-------|------|-------------|
| `ContextGenerator` | `core.py` | Reads `CONTEXT.md`, strips frontmatter, dispatches to adapters |
| `ClaudeAdapter` | `adapters/claude.py` | Writes `CLAUDE.md` with `@import` directive |
| `CodexAdapter` | `adapters/codex.py` | Writes `AGENTS.md` with inlined context body |
