# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# setup.py is the fallback installation script when pyproject.toml does not work
from pathlib import Path

from setuptools import find_packages, setup

__version__ = "3.0.0"

install_requires = [
    # NOTE: verl is intentionally NOT listed here. It is installed editable from
    # the pinned submodule BEFORE this package:
    #   pip install -e third_party/verl --no-deps
    # A bare "verl" entry would let pip silently pull the unrelated public verl
    # package from PyPI. See INSTALL.md.
    "setuptools",
    "accelerate",
    "codetiming",
    "colorlog",
    "datasets",
    "dill",
    "fire",
    "gym",
    "gymnasium",
    "hydra-core",
    "multiprocess==0.70.16",
    "numpy",
    "pandas",
    "peft==0.15.2",
    "psutil",
    "pyarrow>=19.0.0",
    "pybind11",
    "pylatexenc",
    "ray[default]==2.47.1",
    "torchdata",
    # Aligned with requirements-verl.txt (verl 0.9 matrix). The old fork pins
    # (tensordict<=0.6.2, transformers<=4.51.1) are mutually unsatisfiable with
    # the installed verl-0.9 env (tensordict==0.10.0, transformers 4.57.x).
    "tensordict>=0.10",
    "transformers",
    "wandb",
    "packaging>=20.0",
    "qwen-vl-utils[decord]",
    "rdkit",
]

TEST_REQUIRES = ["pytest", "pre-commit", "py-spy"]
PRIME_REQUIRES = ["pyext"]
GEO_REQUIRES = ["mathruler"]
GPU_REQUIRES = ["liger-kernel", "flash-attn"]
MATH_REQUIRES = ["math-verify"]
VLLM_REQUIRES = ["tensordict>=0.10", "vllm>=0.8.5,<=0.12.0"]
SGLANG_REQUIRES = [
    "tensordict>=0.10",
    "sglang[srt,openai]==0.4.6.post5",
    "torch-memory-saver>=0.0.5",
]

RESEARCH_REQUIRES = [
    "swebench",
    "terminal-bench",
    "docker>=7.0.0",
    "pyyaml>=6.0",
]

extras_require = {
    "test": TEST_REQUIRES,
    "prime": PRIME_REQUIRES,
    "geo": GEO_REQUIRES,
    "gpu": GPU_REQUIRES,
    "math": MATH_REQUIRES,
    "vllm": VLLM_REQUIRES,
    "sglang": SGLANG_REQUIRES,
    "research": RESEARCH_REQUIRES,
}


this_directory = Path(__file__).parent
long_description = (this_directory / "README.md").read_text()

setup(
    name="alphaapollo",
    version=__version__,
    packages=find_packages(include=["alphaapollo*"]),
    url="https://github.com/tmlr-group/AlphaApollo",
    license="Apache 2.0",
    author="AlphaApollo maintainers",
    description="AlphaApollo: multi-turn environment-driven RL training framework",
    install_requires=install_requires,
    extras_require=extras_require,
    entry_points={
        "console_scripts": [
            "alphaapollo-context=alphaapollo.research.context.cli:main",
        ],
    },
    include_package_data=True,
    long_description=long_description,
    long_description_content_type="text/markdown",
)
