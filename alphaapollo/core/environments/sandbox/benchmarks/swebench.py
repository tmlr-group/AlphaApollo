"""SWE-bench task loader for the OpenClaw sandbox system.

Loads SWE-bench Verified (or full SWE-bench) task instances from HuggingFace
and converts them to the unified TaskInstance format.

Requires: pip install swebench datasets
"""
from __future__ import annotations

import logging
from typing import Optional

from alphaapollo.core.environments.sandbox.base_env import TaskInstance

logger = logging.getLogger(__name__)

# SWE-bench Docker image name template
DOCKER_IMAGE_TEMPLATE = "swebench/sweb.eval.x86_64.{instance_id}:latest"


class SWEBenchLoader:
    """Loads SWE-bench task instances from HuggingFace datasets.

    Args:
        dataset_name: HuggingFace dataset name. Defaults to SWE-bench Verified.
        split: Dataset split to load. SWE-bench Verified only has 'test'.
    """

    def __init__(
        self,
        dataset_name: str = "princeton-nlp/SWE-bench_Verified",
        split: str = "test",
    ) -> None:
        self._dataset_name = dataset_name
        self._split = split
        self._raw = None

    def _ensure_loaded(self) -> None:
        if self._raw is None:
            try:
                from datasets import load_dataset  # type: ignore[import]
            except ImportError as exc:
                raise ImportError(
                    "datasets package is required for SWEBenchLoader. "
                    "Install with: pip install datasets"
                ) from exc
            logger.info("Loading %s split=%s", self._dataset_name, self._split)
            self._raw = load_dataset(self._dataset_name, split=self._split)

    def load(self) -> list[TaskInstance]:
        """Load all task instances from SWE-bench.

        Returns:
            List of TaskInstance with task_id, task_description, benchmark='swebench',
            and metadata containing repo, base_commit, hints_text, and docker_image.
        """
        self._ensure_loaded()
        instances = []
        for inst in self._raw:
            instance_id: str = inst["instance_id"]
            docker_image = DOCKER_IMAGE_TEMPLATE.format(instance_id=instance_id.replace("/", "_"))
            task = TaskInstance(
                task_id=instance_id,
                task_description=inst["problem_statement"],
                benchmark="swebench",
                metadata={
                    "repo": inst["repo"],
                    "base_commit": inst["base_commit"],
                    "hints_text": inst.get("hints_text", ""),
                    "docker_image": docker_image,
                    "FAIL_TO_PASS": inst.get("FAIL_TO_PASS", []),
                    "PASS_TO_PASS": inst.get("PASS_TO_PASS", []),
                },
            )
            instances.append(task)

        logger.info("Loaded %d SWE-bench instances from %s", len(instances), self._dataset_name)
        return instances

    def __len__(self) -> int:
        self._ensure_loaded()
        return len(self._raw)
