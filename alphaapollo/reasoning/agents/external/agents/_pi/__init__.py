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

"""Private implementation package for the headless Pi external agent adapter.

Supported callers import from ``alphaapollo.reasoning.agents.external.agents.pi``.
Responsibilities are split along the adapter's real boundaries:

- ``config``: environment keys, stderr marker prefixes, compaction/sampling
  normalization, and request-option failure types.
- ``options``: session option validation, child environment assembly, and
  headless Pi argv construction.
- ``events``: assistant message/tool event projection, image-placeholder
  stripping, and per-message usage aggregation.
- ``stream``: ``pi --mode json`` JSONL stream state machine, outcome
  classification, image-isolation markers, and configured-default identity checks.
- ``probes``: preflight CLI version and RPC state queries without model calls.
- ``observation``: initial multimodal observation sidecar staging and public
  lifecycle deadline handoff.
- ``postprocess``: audit artifact capture and post-run stderr verification for
  context budgets, compaction, idle stops, explicit sampling, and turn budgets.
- ``session``: ``PiSession`` and ``CodexViaPiSession`` lifecycle, continuation,
  and single-run orchestration.
"""
