"""PinchBench task loader for the OpenClaw sandbox system.

Loads PinchBench task instances and converts them to the unified
TaskInstance format.

PinchBench contains 23 real-world tasks across 8 categories:
Productivity, Research, Writing, Coding, Analysis, Email, Memory, Skills.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

from alphaapollo.core.environments.sandbox.base_env import TaskInstance

logger = logging.getLogger(__name__)

# Hardcoded task catalog — 23 tasks across 8 categories
# Task IDs follow PinchBench convention: task_NN_slug
PINCHBENCH_TASKS = [
    # Productivity (3 tasks)
    {"task_id": "task_01_calendar", "category": "productivity", "description": "Schedule and manage calendar events with time parsing and conflict detection."},
    {"task_id": "task_02_daily_summary", "category": "productivity", "description": "Generate daily summaries from notes and agenda items."},
    {"task_id": "task_03_task_manager", "category": "productivity", "description": "Manage a task list with priorities, deadlines, and status tracking."},
    # Research (3 tasks)
    {"task_id": "task_04_stock_prices", "category": "research", "description": "Research current stock prices and market data for specified companies."},
    {"task_id": "task_05_market_research", "category": "research", "description": "Synthesize market research from multiple web sources into a structured report."},
    {"task_id": "task_06_fact_check", "category": "research", "description": "Verify factual claims through web search and evidence synthesis."},
    # Writing (3 tasks)
    {"task_id": "task_07_blog_post", "category": "writing", "description": "Write a blog post on a given topic with specified tone and style."},
    {"task_id": "task_08_email_draft", "category": "writing", "description": "Draft professional emails with appropriate tone and structure."},
    {"task_id": "task_09_report", "category": "writing", "description": "Generate a structured report from provided data and requirements."},
    # Coding (3 tasks)
    {"task_id": "task_10_script", "category": "coding", "description": "Write a Python script to automate a specified file processing task."},
    {"task_id": "task_11_file_structure", "category": "coding", "description": "Create a project file structure following specified conventions."},
    {"task_id": "task_12_debug", "category": "coding", "description": "Debug and fix a provided code snippet with identified issues."},
    # Analysis (3 tasks)
    {"task_id": "task_13_spreadsheet", "category": "analysis", "description": "Analyze spreadsheet data and generate summary statistics."},
    {"task_id": "task_14_pdf_analysis", "category": "analysis", "description": "Extract and analyze information from PDF documents."},
    {"task_id": "task_15_data_viz", "category": "analysis", "description": "Process and visualize data from CSV files using Python."},
    # Email (3 tasks)
    {"task_id": "task_16_email_triage", "category": "email", "description": "Triage an inbox by priority, sender, and subject classification."},
    {"task_id": "task_17_email_search", "category": "email", "description": "Search and filter emails by criteria and extract key information."},
    {"task_id": "task_18_email_thread", "category": "email", "description": "Summarize an email thread and identify action items."},
    # Memory (2 tasks)
    {"task_id": "task_19_context_recall", "category": "memory", "description": "Retrieve and synthesize information from a long context window."},
    {"task_id": "task_20_knowledge_base", "category": "memory", "description": "Query and update a knowledge base from previous interactions."},
    # Skills (3 tasks)
    {"task_id": "task_21_clawhub", "category": "skills", "description": "Discover and install OpenClaw skills from ClawHub marketplace."},
    {"task_id": "task_22_skill_compose", "category": "skills", "description": "Compose multiple OpenClaw skills to solve a multi-step task."},
    {"task_id": "task_23_integration", "category": "skills", "description": "Integrate external services via OpenClaw skill plugins."},
]


class PinchBenchLoader:
    """Loads PinchBench task instances.

    Args:
        pinchbench_dir: Optional path to cloned PinchBench repo.
                        If provided, may be used for additional task discovery.
        task_ids: Optional list of specific task IDs to load (subset selection).
        exclude_task_ids: Optional list of task IDs to exclude.
    """

    def __init__(
        self,
        pinchbench_dir: Optional[str] = None,
        task_ids: Optional[list[str]] = None,
        exclude_task_ids: Optional[list[str]] = None,
    ) -> None:
        self._pinchbench_dir = Path(pinchbench_dir) if pinchbench_dir else None
        self._task_ids = set(task_ids) if task_ids else None
        self._exclude_task_ids = set(exclude_task_ids) if exclude_task_ids else set()

    def load(self) -> list[TaskInstance]:
        """Load all task instances from the PinchBench task catalog.

        Returns:
            List of TaskInstance with task_id, task_description,
            benchmark='pinchbench', and metadata containing category.
        """
        instances = []
        for task_def in PINCHBENCH_TASKS:
            task_id = task_def["task_id"]

            # Apply filters
            if self._task_ids is not None and task_id not in self._task_ids:
                continue
            if task_id in self._exclude_task_ids:
                continue

            instance = TaskInstance(
                task_id=task_id,
                task_description=task_def["description"],
                benchmark="pinchbench",
                metadata={
                    "category": task_def["category"],
                    "pinchbench_dir": str(self._pinchbench_dir) if self._pinchbench_dir else None,
                },
            )
            instances.append(instance)

        logger.info("Loaded %d PinchBench instances", len(instances))
        return instances

    def get_task_ids(self) -> list[str]:
        """Return all task IDs without loading full instances."""
        ids = [t["task_id"] for t in PINCHBENCH_TASKS]
        if self._task_ids is not None:
            ids = [i for i in ids if i in self._task_ids]
        if self._exclude_task_ids:
            ids = [i for i in ids if i not in self._exclude_task_ids]
        return ids

    def get_tasks_by_category(self, category: str) -> list[TaskInstance]:
        """Return all tasks in a specific category.

        Args:
            category: One of: productivity, research, writing, coding,
                      analysis, email, memory, skills

        Returns:
            List of TaskInstance for the requested category.
        """
        instances = self.load()
        return [t for t in instances if t.metadata.get("category") == category]
