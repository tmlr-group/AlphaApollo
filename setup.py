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

# setup.py is a thin shim retained only for `pip install -e .` legacy/back-compat.
#
# pyproject.toml's [project] table is AUTHORITATIVE under PEP 621/PEP 517: it owns
# name/version/metadata, the full dependency set, and all optional-dependencies
# (extras). Those fields are NOT declared here on purpose — if they were, setuptools
# would silently ignore them (a field not listed in [project].dynamic cannot be set
# from setup()), producing divergent, misleading config. Edit pyproject.toml instead.
#
# verl is installed editable from the pinned submodule BEFORE this package and is
# intentionally not a dependency anywhere (see INSTALL.md):
#   pip install -e third_party/verl --no-deps
from setuptools import setup

setup()
