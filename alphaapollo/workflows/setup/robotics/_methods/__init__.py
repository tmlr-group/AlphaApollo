# Copyright 2026 TMLR Group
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

"""Private implementation package for Robotics workflow method setup.

The supported import surface is ``alphaapollo.workflows.setup.robotics.methods``.
Internal modules form a strict acyclic DAG:

- ``specs``: shared method specs, constants, and pure helper primitives.
- ``workspace``: episode workspace, shell, skills, and robot CLI validation.
- ``capabilities``: robot tool grant and default-toolset capability resolution.
- ``policies``: VLA/review limits, stall/idle policies, and runtime policy checks.
- ``validation``: single-Agent and Workflow method option validation.
- ``fixtures``: fake and replay evaluation method specs and builders.
- ``identity``: location-free method, workspace, VLA, and memory identity projection.
- ``builder``: live session, runtime, verifier, and workflow method assembly.
"""
