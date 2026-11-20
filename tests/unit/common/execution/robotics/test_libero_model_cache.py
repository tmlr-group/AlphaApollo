"""Native reset cache scopes never leak into another task/thread."""

import sys
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from types import ModuleType, SimpleNamespace

import pytest

from alphaapollo.domains.robotics.runtime.backends.libero.model_cache import compiled_models


@pytest.fixture
def binding(monkeypatch):
    calls = []

    class Model:
        def __init__(self, native):
            self._model = native

        def get_xml(self):
            return "export:" + self._model

    class Sim:
        def __init__(self, native):
            self.model = Model(native)

        @classmethod
        def from_xml_string(cls, xml):
            calls.append(xml)
            return cls(xml)

    modules = {
        name: ModuleType(name)
        for name in ("robosuite", "robosuite.utils", "robosuite.utils.binding_utils", "mujoco")
    }
    modules["robosuite.utils.binding_utils"].MjSim = Sim
    modules["mujoco"].MjModel = SimpleNamespace(
        from_xml_string=lambda xml: calls.append("export:" + xml)
    )
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    return Sim, calls


def test_hit_uses_fresh_model_and_reset_scope_is_restored(binding):
    Sim, calls = binding
    saved = []
    cache = SimpleNamespace(
        lookup=lambda xml: SimpleNamespace(key="key", model="cached"),
        save=lambda key, model: saved.append((key, model)),
    )
    with compiled_models(cache):
        first = Sim.from_xml_string("xml")
        second = Sim.from_xml_string("xml")
    assert first.model is not second.model
    assert first.model.get_xml() == "export:cached"
    assert calls == ["export:xml"]
    assert Sim.from_xml_string("ordinary").model._model == "ordinary"
    assert calls[-1] == "ordinary" and saved == []


def test_exception_restores_scope_and_unsupported_xml_uses_original(binding):
    Sim, calls = binding
    saved = []
    cache = SimpleNamespace(
        lookup=lambda xml: SimpleNamespace(key=None, model=None),
        save=lambda key, model: saved.append((key, model)),
    )
    with pytest.raises(ValueError, match="abort"):
        with compiled_models(cache):
            assert Sim.from_xml_string("unsupported").model._model == "unsupported"
            raise ValueError("abort")
    Sim.from_xml_string("ordinary")
    assert calls == ["unsupported", "ordinary"] and saved == [(None, "unsupported")]


def test_legacy_experimental_cache_is_not_wrapped_again(binding):
    Sim, _ = binding
    Sim.from_xml_string.__func__._compiled_cache_installed = True
    with pytest.raises(RuntimeError, match="experimental cache bootstrap"):
        with compiled_models(object()):
            pass


def test_cache_scope_is_isolated_between_worker_threads(binding):
    Sim, calls = binding
    barrier = Barrier(2)
    cache = SimpleNamespace(
        lookup=lambda xml: SimpleNamespace(key=None, model="cached"),
        save=lambda *args: None,
    )

    def cached():
        with compiled_models(cache):
            barrier.wait(timeout=3)
            result = Sim.from_xml_string("cached-thread").model._model
            barrier.wait(timeout=3)
            return result

    def ordinary():
        barrier.wait(timeout=3)
        result = Sim.from_xml_string("ordinary-thread").model._model
        barrier.wait(timeout=3)
        return result

    with ThreadPoolExecutor(max_workers=2) as pool:
        first, second = pool.submit(cached), pool.submit(ordinary)
        assert first.result(timeout=5) == "cached"
        assert second.result(timeout=5) == "ordinary-thread"
    assert calls == ["ordinary-thread"]
