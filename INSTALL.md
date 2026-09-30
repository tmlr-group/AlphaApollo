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

The Learning runtime pins the unmodified official verl v0.9.1 release at
`1876b06d0a3e4e71e06230be10af14492ca8a75b` from
`https://github.com/verl-project/verl.git`. It does not require a personal fork.
Use a separate Python 3.12 training environment and keep this pin unchanged:

```bash
git submodule update --init third_party/verl
test "$(git -C third_party/verl rev-parse HEAD)" = \
  "1876b06d0a3e4e71e06230be10af14492ca8a75b"
python -m pip install -e ".[learning]"
python -m pip install -e third_party/verl
```

GPU rollout engines such as vLLM or SGLang still follow verl's platform-specific
installation guide. They remain optional and are imported only on the Learning
runtime path.

This is an explicit upgrade from the previous official `74cebc50` pin. The
release preserves full-precision FSDP weight synchronization, serializes explicit
false vLLM flags, and permits NumPy 2 required by current vLLM dependencies.
Apollo's on-policy adapters use the release's `main_ppo_v0.BaseTaskRunner`;
training remains on the existing V0 trainer, not the new V1 pipeline. SFT
continues through `verl.trainer.sft_trainer.run_sft`.

Respect verl's Transformers bound (`>=5.5.3,!=5.6.0,<5.11`) when resolving the
environment. A compatible CUDA profile is Torch 2.10.0, vLLM 0.19.1,
Transformers 5.10.2, tokenizers 0.22.2, PEFT 0.18.1, and NumPy 2.2.6.
FlashAttention must be built for that Torch/CUDA ABI. Run `python -m pip check`
and the actual trainer imports; an editable install alone is not a runtime check.
The native HF exporter can still label FP32 tensors as BF16: consumers publishing
full-weight checkpoints must validate their reload dtype against the saved
tensors (Hebe performs this at its export boundary).

The Robotics evaluator has a separate, locked Python 3.11 environment because
its simulator stack is not compatible with every AlphaApollo domain runtime:

```bash
bash requirements/install.sh robotics --env libero
```

This installs only the LIBERO evaluator and lightweight OpenPI client. The
OpenPI JAX/CUDA server remains process- and environment-separated. See
[`docs/environments/robotics.md`](docs/environments/robotics.md) for system
prerequisites, verification, and environment ownership.
