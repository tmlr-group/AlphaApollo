# Installation

The clean foundation is CPU-installable and has no mandatory runtime
dependencies beyond Python 3.10+.

```bash
python -m pip install -e .
```

Install only the capability you are working on:

```bash
python -m pip install -e ".[api]"   # OpenAI-compatible API transport
python -m pip install -e ".[test]"  # Common test suite
python -m pip install -e ".[dev]"   # API + tests + Ruff
```

Learning owners will define verl/torch/vLLM/SGLang installation when the
Learning package is migrated. Those dependencies do not belong to the Common
foundation.
