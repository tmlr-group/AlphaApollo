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
import os
from pathlib import Path

from setuptools import find_packages, setup

project_root = os.path.dirname(os.path.abspath(__file__))
verl_root = os.path.join(project_root, "alphaapollo", "core", "generation", "verl")

with open(os.path.join(verl_root, "version", "version")) as f:
    __version__ = f.read().strip()

install_requires = [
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
    "networkx",
    "peft==0.15.2",
    "psutil",
    "pyarrow>=19.0.0",
    "pybind11",
    "pylatexenc",
    "faiss-cpu",
    "rank_bm25",
    "ray[default]==2.47.1",
    "sentence-transformers",
    "torchdata",
    "tensordict<=0.6.2",
    "transformers<=4.51.1",
    "wandb",
    "packaging>=20.0",
    "qwen-vl-utils[decord]",
    "rdkit",
]

TEST_REQUIRES = ["pytest", "pre-commit", "py-spy"]
PRIME_REQUIRES = ["pyext"]
GEO_REQUIRES = ["mathruler"]
GPU_REQUIRES = ["liger-kernel", "flash-attn"]
MATH_REQUIRES = ["math-verify"]  # Add math-verify as an optional dependency
VLLM_REQUIRES = ["tensordict<=0.6.2", "vllm==0.8.5"]
SGLANG_REQUIRES = [
    "tensordict<=0.6.2",
    "sglang[srt,openai]==0.4.6.post5",
    "torch-memory-saver>=0.0.5",
    "torch==2.6.0",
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
    name="verl",
    version=__version__,
    package_dir={
        "": "alphaapollo/core/generation",  # install top-level package `verl`
        "alphaapollo.environments": "alphaapollo/core/environments",  # required by verl (can't edit verl)
        "alphaapollo.research": "alphaapollo/research",  # research subpackage
    },
    packages=find_packages(where="alphaapollo/core/generation")
    + ["alphaapollo.environments"]
    + [
        f"alphaapollo.environments.{p}"
        for p in find_packages(where="alphaapollo/core/environments")
    ]
    + ["alphaapollo.research"]
    + [
        f"alphaapollo.research.{p}"
        for p in find_packages(where="alphaapollo/research")
    ],
    url="https://github.com/volcengine/verl",
    license="Apache 2.0",
    author="Bytedance - Seed - MLSys",
    author_email="zhangchi.usc1992@bytedance.com, gmsheng@connect.hku.hk",
    description="verl: Volcano Engine Reinforcement Learning for LLM",
    install_requires=install_requires,
    extras_require=extras_require,
    entry_points={
        "console_scripts": [
            "alphaapollo-context=alphaapollo.research.context.cli:main",
        ],
    },
    package_data={
        "": ["version/*"],
        "verl": ["trainer/config/*.yaml"],
    },
    include_package_data=True,
    long_description=long_description,
    long_description_content_type="text/markdown",
)
