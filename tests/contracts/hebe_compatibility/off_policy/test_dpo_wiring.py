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

"""Entry dispatch + config-namespace gates for offline DPO (no GPU, no distributed)."""

from __future__ import annotations

import pytest
from alphacore_cli import off_policy as main_off_policy
from hydra import compose, initialize_config_module
from omegaconf import OmegaConf

_CONFIG_PACKAGE = "alphahebe.backends.verl.configs"


def _resolve(config_name: str):
    with initialize_config_module(config_module=_CONFIG_PACKAGE, version_base=None):
        return compose(config_name=config_name)


def test_dpo_config_resolves_without_touching_verl_dataclass_namespaces():
    """Training knobs resolve under alphahebe.*, never in a verl namespace."""
    config = _resolve("dpo")

    assert config.alphahebe.off_policy_algo == "dpo"
    assert config.alphahebe.dpo.loss_type == "sigmoid"
    assert pytest.approx(config.alphahebe.dpo.beta) == 0.1
    # v1 batching invariants are config-level, not just runtime asserts
    assert config.data.use_dynamic_bsz is False
    assert config.data.micro_batch_size_per_gpu % 2 == 0
    assert config.data.pad_mode == "no_padding"
    # no stray codapo-style knob leaked into a strict verl dataclass namespace
    assert "dpo" not in config.data
    OmegaConf.resolve(config)  # interpolations (e.g. reference_model_path) must not dangle


@pytest.mark.parametrize("namespace", ["alphahebe", "alphaapollo"])
def test_main_entry_dispatches_dpo(monkeypatch, namespace):
    import verl.trainer.sft_trainer as sft_trainer
    from alphahebe.backends.verl.offline import dpo
    from alphahebe.backends.verl.runtime import provenance

    called = {}
    order = []
    monkeypatch.setattr(provenance, "verify_runtime", lambda: order.append("verified"))
    monkeypatch.setattr(sft_trainer, "auto_set_device", lambda config: order.append("device"))

    def dispatch(config):
        order.append("dpo")
        called["dpo"] = config

    monkeypatch.setattr(dpo, "run_dpo", dispatch)
    config = OmegaConf.create(
        {
            namespace: {"off_policy_algo": "dpo"},
            "model": {"path": "fixture-model"},
            "data": {"train_files": ["fixture.parquet"]},
        }
    )

    main_off_policy.main_entry(config)

    assert order == ["verified", "device", "dpo"]
    assert called["dpo"].alphahebe.off_policy_algo == "dpo"
    if namespace == "alphaapollo":
        assert called["dpo"].alphaapollo.off_policy_algo == "dpo"
        assert "alphahebe" not in config
        assert called["dpo"] is not config
    else:
        assert called["dpo"] is config
        assert "alphaapollo" not in config
    assert called["dpo"].model == config.model
    assert called["dpo"].data == config.data


def test_main_entry_defaults_to_verl_native_sft(monkeypatch):
    import verl.trainer.sft_trainer as sft_trainer
    from alphahebe.backends.verl.runtime import provenance

    called = {}
    order = []
    monkeypatch.setattr(provenance, "verify_runtime", lambda: order.append("verified"))
    monkeypatch.setattr(sft_trainer, "auto_set_device", lambda config: order.append("device"))

    def dispatch(config):
        order.append("sft")
        called["sft"] = config

    monkeypatch.setattr(sft_trainer, "run_sft", dispatch)
    config = OmegaConf.create(
        {
            "alphaapollo": {},
            "model": {"path": "fixture-model"},
            "data": {"train_files": ["fixture.parquet"]},
        }
    )  # no off_policy_algo → SFT passthrough

    main_off_policy.main_entry(config)

    assert order == ["verified", "device", "sft"]
    assert called["sft"] is config


@pytest.mark.parametrize("algorithm", ["dpo", "sft"])
def test_refused_runtime_admission_prevents_device_and_training_dispatch(monkeypatch, algorithm):
    import verl.trainer.sft_trainer as sft_trainer
    from alphahebe.backends.verl.offline import dpo
    from alphahebe.backends.verl.runtime import provenance

    failure = RuntimeError("fixture pinned-runtime admission refused")
    order = []

    def refuse():
        order.append("verified")
        raise failure

    monkeypatch.setattr(provenance, "verify_runtime", refuse)
    monkeypatch.setattr(sft_trainer, "auto_set_device", lambda config: order.append("device"))
    monkeypatch.setattr(sft_trainer, "run_sft", lambda config: order.append("sft"))
    monkeypatch.setattr(dpo, "run_dpo", lambda config: order.append("dpo"))
    config = OmegaConf.create(
        {
            "alphaapollo": {"off_policy_algo": algorithm},
            "model": {"path": "fixture-model"},
            "data": {"train_files": ["fixture.parquet"]},
        }
    )

    with pytest.raises(RuntimeError) as caught:
        main_off_policy.main_entry(config)

    assert caught.value is failure
    assert order == ["verified"]


def test_main_entry_rejects_unknown_algorithm():
    config = OmegaConf.create({"alphaapollo": {"off_policy_algo": "kto"}})

    with pytest.raises(ValueError, match="Unsupported off-policy algorithm"):
        main_off_policy.main_entry(config)


def test_missing_model_is_rejected_before_training():
    config = OmegaConf.create({"alphaapollo": {"off_policy_algo": "dpo"}})
    with pytest.raises(ValueError, match="model.path requires an explicit"):
        main_off_policy.main_entry(config)


def test_conflicting_training_namespaces_are_rejected():
    config = OmegaConf.create(
        {
            "alphaapollo": {"off_policy_algo": "dpo"},
            "alphahebe": {"off_policy_algo": "sft"},
        }
    )
    with pytest.raises(ValueError, match="conflicting"):
        main_off_policy.main_entry(config)
