"""Public identities and loader behavior after benchmark package grouping."""

from alphaapollo.common.execution.robotics import backends
from alphaapollo.common.execution.robotics.backends import harness, libero, robocasa
from alphaapollo.common.execution.robotics.backends.libero import observation, tasks
from alphaapollo.common.execution.robotics.backends.robocasa import backend


def test_public_backend_exports_keep_one_class_identity():
    assert backends.LiberoBackend is libero.LiberoBackend
    assert harness.HarnessBackend is libero.LiberoBackend
    assert harness.load is libero.load
    assert harness.validate is libero.validate
    assert libero.LiberoBackend.__module__ == (
        "alphaapollo.common.execution.robotics.backends.libero"
    )
    assert backends.RoboCasaBackend is robocasa.RoboCasaBackend is backend.RoboCasaBackend
    assert robocasa.RoboCasaBackend.__module__ == (
        "alphaapollo.common.execution.robotics.backends.robocasa.backend"
    )


def test_libero_public_protocol_helpers_keep_canonical_identity():
    assert libero.LiberoConformanceError is tasks.LiberoConformanceError
    assert libero.validate_libero_task is tasks.validate_libero_task
    assert libero._encode_png is observation._encode_png
    assert libero._to_json is observation._to_json


def test_robocasa_exports_keep_canonical_identity():
    assert robocasa.validate_robocasa_task is backend.validate_robocasa_task
    assert robocasa.load is backend.load
    assert robocasa.validate is backend.validate


def test_generic_and_legacy_harness_loaders_keep_distinct_signatures(monkeypatch):
    calls = []

    class Constructed:
        def __init__(self, **options):
            self.options = options

    def resolve(module, name):
        calls.append((module, name))
        return Constructed

    monkeypatch.setattr(harness, "resolve", resolve)
    generic = harness.create("constructed.module", "Benchmark", seed=23)
    legacy = harness.load(suite="libero_spatial", seed=7)
    assert generic.options == {"seed": 23}
    assert legacy.options == {"suite": "libero_spatial", "seed": 7}
    assert calls == [
        ("constructed.module", "Benchmark"),
        ("vla_eval.benchmarks.libero.benchmark", "LIBEROBenchmark"),
    ]
    assert harness.validate is libero.validate
