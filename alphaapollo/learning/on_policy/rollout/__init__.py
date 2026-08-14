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

"""Multi-turn rollout collection owned by the Learning runtime."""

from alphaapollo.learning.on_policy.rollout.collector import (
    TrajectoryCollector as TrajectoryCollector,
)
from alphaapollo.learning.on_policy.rollout.reasoning_consumer import (
    LearningTrajectory as LearningTrajectory,
)
from alphaapollo.learning.on_policy.rollout.reasoning_consumer import (
    LearningTrajectoryBatch as LearningTrajectoryBatch,
)
from alphaapollo.learning.on_policy.rollout.reasoning_consumer import (
    LearningTurn as LearningTurn,
)
from alphaapollo.learning.on_policy.rollout.utils import adjust_batch as adjust_batch

__all__ = [
    "LearningTrajectory",
    "LearningTrajectoryBatch",
    "LearningTurn",
    "TrajectoryCollector",
    "adjust_batch",
]
