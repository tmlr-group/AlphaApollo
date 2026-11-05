"""Exercise the official V0 extension boundary without starting GPU workers."""

from types import SimpleNamespace

import pytest

pytest.importorskip("verl")
pytest.importorskip("ray")
pytest.importorskip("torch")


def test_apollo_task_runner_uses_official_registration_boundary():
    from alphahebe.integrations.apollo.on_policy.task_runner import AlphaApolloTaskRunner
    from verl.trainer.main_ppo_v0 import BaseTaskRunner

    runner = AlphaApolloTaskRunner()
    assert isinstance(runner, BaseTaskRunner)
    assert runner.role_worker_mapping == {}
    assert runner.mapping == {}


def test_hf_runner_delegates_datasets_and_updates_to_native_trainer(monkeypatch):
    from alphahebe.backends.verl.hf_task_runner import AlphaApolloHFTaskRunner
    from omegaconf import OmegaConf
    from verl.trainer.ppo import ray_trainer, utils
    from verl.utils import config as config_utils

    config = OmegaConf.create(
        {
            "actor_rollout_ref": {"model": {}},
            "data": {
                "train_files": ["train.parquet"],
                "val_files": ["heldout.parquet"],
                "train_max_samples": 7,
                "val_max_samples": 3,
            },
        }
    )
    model = SimpleNamespace(tokenizer=object(), processor=object())
    calls, datasets, captured = [], [], {}
    runner = AlphaApolloHFTaskRunner()
    for name in (
        "add_critic_worker",
        "add_reward_model_resource_pool",
        "add_teacher_model_resource_pool",
        "add_ref_policy_worker",
    ):
        monkeypatch.setattr(runner, name, lambda *args, name=name: calls.append(name))
    monkeypatch.setattr(runner, "add_actor_rollout_worker", lambda config: ("actor", "group"))
    monkeypatch.setattr(runner, "init_resource_pool_mgr", lambda config: "pool")
    monkeypatch.setattr(utils, "need_critic", lambda config: False)
    monkeypatch.setattr(utils, "need_reference_policy", lambda config: False)
    monkeypatch.setattr(config_utils, "validate_config", lambda **kwargs: calls.append("validate"))
    monkeypatch.setattr(config_utils, "omega_conf_to_dataclass", lambda config: model)

    def dataset(paths, data, tokenizer, processor, **kwargs):
        assert tokenizer is model.tokenizer and processor is model.processor
        datasets.append((list(paths), kwargs))
        return list(paths)

    monkeypatch.setattr(utils, "create_rl_dataset", dataset)
    monkeypatch.setattr(utils, "create_rl_sampler", lambda config, data: ("sampler", data))

    class Trainer:
        def __init__(self, **kwargs):
            captured.update(kwargs)

        def init_workers(self):
            calls.append("init")

        def fit(self):
            calls.append("fit")

    monkeypatch.setattr(ray_trainer, "RayPPOTrainer", Trainer)
    runner.run(config)
    assert datasets == [
        (["train.parquet"], {"is_train": True, "max_samples": 7}),
        (["heldout.parquet"], {"is_train": False, "max_samples": 3}),
    ]
    assert captured["train_sampler"] == ("sampler", ["train.parquet"])
    assert captured["resource_pool_manager"] == "pool"
    assert captured["ray_worker_group_cls"] == "group"
    assert calls[-3:] == ["validate", "init", "fit"]
