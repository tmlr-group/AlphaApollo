"""Tests for SWEBenchLoader.

Unit tests do not require network access. Integration tests (loading from HuggingFace)
are marked @pytest.mark.network and skipped by default.
"""
import pytest
from alphaapollo.core.environments.sandbox.base_env import TaskInstance
from alphaapollo.core.environments.sandbox.benchmarks.swebench import SWEBenchLoader, DOCKER_IMAGE_TEMPLATE


def test_swebench_loader_constructs():
    loader = SWEBenchLoader()
    assert loader is not None


def test_swebench_loader_custom_dataset():
    loader = SWEBenchLoader(dataset_name="princeton-nlp/SWE-bench", split="test")
    assert loader._dataset_name == "princeton-nlp/SWE-bench"
    assert loader._split == "test"


def test_docker_image_template_format():
    instance_id = "astropy__astropy-1234"
    image = DOCKER_IMAGE_TEMPLATE.format(instance_id=instance_id)
    assert "swebench" in image
    assert "astropy__astropy-1234" in image


@pytest.mark.network
def test_loader_returns_task_instances():
    """Loads first 3 instances from SWE-bench Verified. Requires network."""
    pytest.importorskip("datasets")
    loader = SWEBenchLoader()
    instances = loader.load()
    assert len(instances) > 0
    assert all(isinstance(t, TaskInstance) for t in instances)


@pytest.mark.network
def test_task_instance_has_required_fields():
    """Each TaskInstance has all required fields. Requires network."""
    pytest.importorskip("datasets")
    loader = SWEBenchLoader()
    instances = loader.load()
    first = instances[0]
    assert first.task_id != ""
    assert first.task_description != ""
    assert first.benchmark == "swebench"
    assert "repo" in first.metadata
    assert "base_commit" in first.metadata
    assert "docker_image" in first.metadata


@pytest.mark.network
def test_task_description_is_nonempty():
    """All task descriptions are non-empty strings. Requires network."""
    pytest.importorskip("datasets")
    loader = SWEBenchLoader()
    instances = loader.load()
    assert all(len(t.task_description) > 0 for t in instances)
