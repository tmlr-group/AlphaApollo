# Copyright 2025 Nanyang Technological University (NTU), Singapore
# and the verl-agent (GiGPO) team.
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

"""Import-safe stub for AlphaApolloTaskRunner (D-10).

Phase 4 (CONFIG-04) fills the run() body with the full envs/traj_collector injection
and run_ppo(task_runner_class=...) live path.
See ref/poc-scaffold/task_runner.py for the full implementation target.
"""

from __future__ import annotations

import ray
from verl.trainer.main_ppo import TaskRunner, create_rl_dataset, create_rl_sampler


class AlphaApolloTaskRunner(TaskRunner):
    def run(self, config):
        raise NotImplementedError(
            "Phase 4 (CONFIG-04): fill run_ppo(task_runner_class=...) live path. "
            "See ref/poc-scaffold/task_runner.py for the full implementation."
        )
