# Installation

The clean foundation is CPU-installable on Python 3.10+. Its only mandatory
non-stdlib dependency is Pydantic v2 for compatible serialized contracts.

```bash
python -m pip install -e .
```

Install only the capability you are working on:

```bash
python -m pip install -e ".[api]"   # OpenAI-compatible API transport
python -m pip install -e ".[test]"  # Contract/Common test suite
python -m pip install -e ".[dev]"   # API + tests + Ruff
```

Learning owners will define verl/torch/vLLM/SGLang installation when the
Learning package is migrated. Those dependencies do not belong to the Common
foundation.
