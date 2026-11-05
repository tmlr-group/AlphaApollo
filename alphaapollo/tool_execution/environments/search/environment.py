# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"search Environment implementations."

from __future__ import annotations

import concurrent.futures
import json
import logging
import re
import string
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import requests
from omegaconf import OmegaConf

from alphaapollo.reasoning.verification.answers.text import answer_block
from alphaapollo.tool_execution.environments.base import (
    BaseEnvironment,
    EnvironmentContext,
    EnvironmentInitResult,
    EnvironmentTransition,
)
from alphaapollo.tool_execution.environments.registry import (
    boolean,
    finite_float,
    integer,
    value_or_default,
)
from alphaapollo.tool_execution.environments.search.projection import search_projection

SessionFactory = Callable[[], requests.Session]
# Reading the declared answer is the canonical last-complete-``<answer>`` scan
# from ``grader.text``: episode termination and the exact-match score must see
# the same block a grader would. ``search/projection.py`` keeps its own scan
# because it answers a different question -- it takes the *first* block and
# counts tags to judge response format validity -- so the two must not merge.
_SEARCH = re.compile(r"<search>(.*?)</search>", re.IGNORECASE | re.DOTALL)
logger = logging.getLogger(__name__)


def _normalize_answer(value: str) -> str:
    value = value.casefold()
    value = "".join(character for character in value if character not in string.punctuation)
    value = re.sub(r"\b(a|an|the)\b", " ", value)
    return " ".join(value.split())


def _targets(ground_truth: Any) -> list[str]:
    if isinstance(ground_truth, Mapping):
        ground_truth = ground_truth.get("target", ground_truth.get("answer", []))
    if isinstance(ground_truth, str):
        return [ground_truth]
    if isinstance(ground_truth, (bytes, bytearray, Mapping)):
        return []
    try:
        return [str(item) for item in ground_truth]
    except TypeError:
        # Search-R1 parquet targets load as numpy arrays rather than
        # collections.abc.Sequence. Accept any other finite iterable while
        # keeping scalar/mapping values out of the answer set.
        return []


def _exact_match(action: str, ground_truth: Any) -> float:
    declared = answer_block(action)
    if declared is None:
        return 0.0
    prediction = _normalize_answer(declared.strip())
    return float(any(prediction == _normalize_answer(item) for item in _targets(ground_truth)))


def _format_retrieval(response: Mapping[str, Any]) -> str:
    formatted_batches: list[str] = []
    for batch in response.get("result", []):
        passages = []
        for index, item in enumerate(batch):
            document = item.get("document", {}) if isinstance(item, Mapping) else {}
            passages.append(f"Doc {index + 1}: {str(document.get('contents', '')).strip()}")
        if passages:
            formatted_batches.append("\n".join(passages))
    result = "\n---\n".join(formatted_batches) or "No search results found."
    return json.dumps({"result": result})


class SearchSession:
    """One question/answer episode backed by an HTTP retrieval endpoint."""

    def __init__(
        self,
        search_url: str,
        *,
        topk: int,
        timeout: float,
        log_requests: bool,
        session_factory: SessionFactory = requests.Session,
    ):
        self.search_url = search_url
        self.topk = topk
        self.timeout = timeout
        self.log_requests = log_requests
        self.session = session_factory()
        self.max_turns = 1
        self.turns = 0
        self.done = False
        self.ground_truth: Any = None
        self.data_source = "search"

    def reset(self, extras: Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
        if "ground_truth" not in extras or "question" not in extras:
            raise KeyError("Search reset requires ground_truth and question")
        self.ground_truth = extras["ground_truth"]
        self.max_turns = int(extras.get("max_turns", 3))
        self.turns = 0
        self.done = False
        self.data_source = str(extras.get("data_source", "search"))
        return str(extras["question"]), {"data_source": self.data_source, "won": False}

    def _retrieve(self, query: str) -> str:
        if self.log_requests:
            logger.info(
                "Search request: url=%s topk=%d query=%r", self.search_url, self.topk, query
            )
        response = self.session.post(
            self.search_url,
            json={"query": query, "topk": self.topk, "return_scores": True},
            headers={"Content-Type": "application/json", "Accept": "application/json"},
            timeout=self.timeout,
        )
        response.raise_for_status()
        payload = response.json()
        if self.log_requests:
            logger.info("Search response: url=%s query=%r", self.search_url, query)
        return _format_retrieval(payload)

    def step(self, action: str) -> tuple[str, float, bool, dict[str, Any]]:
        if self.done:
            return (
                "",
                0.0,
                True,
                {
                    "data_source": self.data_source,
                    "won": False,
                    "already_done": True,
                    "tool_calling": False,
                },
            )
        self.turns += 1
        self.done = answer_block(action) is not None or self.turns >= self.max_turns
        reward = _exact_match(action, self.ground_truth) if self.done else 0.0
        if self.done:
            return (
                "",
                reward,
                True,
                {
                    "data_source": self.data_source,
                    "won": bool(reward >= 1.0),
                    "tool_calling": False,
                    "postprocessed_action": action,
                },
            )

        search = _SEARCH.search(action)
        query = search.group(1).strip() if search else ""
        try:
            result = self._retrieve(query) if query else ""
            observation = f"<information>{result}</information>" if result else ""
            error = None
        except Exception as exc:
            observation = str(exc)
            error = str(exc)
        return (
            observation,
            0.0,
            False,
            {
                "data_source": self.data_source,
                "won": False,
                "tool_calling": True,
                "tool_name": "search",
                "tool_input": [query],
                "search_error": error,
                "postprocessed_action": action,
            },
        )

    def close(self) -> None:
        self.session.close()


class SearchVectorEnv:
    """Stable-order threaded facade over independent search sessions."""

    def __init__(
        self,
        *,
        seed: int,
        env_num: int,
        group_n: int,
        is_train: bool,
        env_config: Any,
        session_factory: SessionFactory = requests.Session,
    ):
        del seed, is_train
        self.env_num = env_num
        self.group_n = group_n
        self.batch_size = env_num * group_n
        self.max_steps = integer(env_config.max_steps, name="env.max_steps", minimum=1)
        search_config = env_config.search
        configured_urls = OmegaConf.select(search_config, "search_url")
        urls = (
            [configured_urls] if isinstance(configured_urls, str) else list(configured_urls or [])
        )
        if not urls:
            raise ValueError("Search registration requires env.search.search_url")
        topk = integer(
            value_or_default(OmegaConf.select(search_config, "topk"), 3),
            name="env.search.topk",
            minimum=1,
        )
        timeout = finite_float(
            value_or_default(OmegaConf.select(search_config, "timeout"), 60.0),
            name="env.search.timeout",
            minimum=0.0,
            exclusive_minimum=True,
        )
        log_requests = boolean(
            value_or_default(OmegaConf.select(search_config, "log_requests"), False),
            name="env.search.log_requests",
        )
        self.sessions = [
            SearchSession(
                str(urls[index % len(urls)]),
                topk=topk,
                timeout=timeout,
                log_requests=log_requests,
                session_factory=session_factory,
            )
            for index in range(self.batch_size)
        ]
        workers = integer(
            value_or_default(OmegaConf.select(search_config, "max_workers"), 256),
            name="env.search.max_workers",
            minimum=1,
        )
        self._executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=min(self.batch_size, workers)
        )
        self._active_size = self.batch_size
        self._closed = False

    def reset(self, kwargs: Sequence[Mapping[str, Any]] | None = None):
        if kwargs is None:
            raise ValueError("Search reset requires env_kwargs from the dataset")
        if len(kwargs) > self.batch_size:
            raise ValueError(f"Expected at most {self.batch_size} reset kwargs, got {len(kwargs)}")
        self._active_size = len(kwargs)
        inputs = [dict(item, max_turns=self.max_steps) for item in kwargs]
        futures = [
            self._executor.submit(self.sessions[index].reset, inputs[index])
            for index in range(self._active_size)
        ]
        results = [future.result() for future in futures]
        return tuple(map(list, zip(*results, strict=False)))

    def step(self, actions: Sequence[str]):
        if len(actions) != self._active_size:
            raise ValueError(f"Expected {self._active_size} actions, got {len(actions)}")
        futures = [
            self._executor.submit(self.sessions[index].step, actions[index])
            for index in range(self._active_size)
        ]
        results = [future.result() for future in futures]
        return tuple(map(list, zip(*results, strict=False)))

    def close(self):
        if self._closed:
            return
        for session in self.sessions:
            session.close()
        self._executor.shutdown(wait=True)
        self._closed = True


def build_search_envs(
    *,
    seed: int = 0,
    env_num: int = 1,
    group_n: int = 1,
    is_train: bool = True,
    env_config: Any,
):
    return SearchVectorEnv(
        seed=seed,
        env_num=env_num,
        group_n=group_n,
        is_train=is_train,
        env_config=env_config,
    )


class SearchEnvironment(BaseEnvironment[str, str]):
    """Adapt one Search session to the common environment contract."""

    def __init__(self, session: SearchSession) -> None:
        self._session = session
        self._active = False
        self._closed = False

    def init(self, context: EnvironmentContext) -> EnvironmentInitResult:
        if self._active or self._closed:
            raise RuntimeError("Search environment cannot be initialized in its current state")
        payload = dict(context.task_payload)
        payload.setdefault("question", context.user_prompt)
        observation, info = self._session.reset(payload)
        self._active = True
        return EnvironmentInitResult(observation=observation, metadata=info)

    def step(self, action: str) -> EnvironmentTransition:
        if not self._active or self._closed:
            raise RuntimeError("Search environment must be active before step")
        projected, _, format_valid, env_valid = search_projection(
            [action], return_validity_details=True
        )
        observation, reward, done, info = self._session.step(projected[0])
        metadata = dict(info or {})
        success = bool(metadata.get("won", False)) if done else None
        reason = metadata.get("termination_reason") or ("success" if success else "task_terminated")
        if done:
            self._active = False
        return EnvironmentTransition(
            observation=observation,
            reward=reward,
            done=bool(done),
            success=success,
            response_format_valid=bool(format_valid[0]),
            env_action_valid=bool(env_valid[0]),
            termination_reason=str(reason) if done else None,
            metadata=metadata,
            executed_action=projected[0],
        )

    def terminate(self, reason: str = "runtime_requested") -> None:
        super().terminate(reason)
        self._active = False

    def close(self) -> None:
        if not self._closed:
            self._session.close()
            self._active = False
            self._closed = True
