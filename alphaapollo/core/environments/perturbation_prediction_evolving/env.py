import json
import re
from typing import Any, Dict, List, Optional, Tuple

from omegaconf import DictConfig

from alphaapollo.core.environments.informal_math_evolving.base_text_env import (
    BaseTextEnv,
    BaseTextEnvStepOutput,
    ConversationType,
)
from alphaapollo.core.environments.perturbation_prediction_evolving.utils.checker import (
    PerturbationPredictionResult,
    check_perturbation_prediction,
    format_checker_report,
)
from alphaapollo.core.environments.perturbation_prediction_evolving.utils.tools import (
    compact_json,
    parse_tool_payload,
    perturbation_baseline,
    perturbation_data_summary,
    perturbation_model,
    perturbation_validate,
)
from alphaapollo.core.tools import InformalMathToolGroup


class PerturbationPredictionEvolvingEnv(BaseTextEnv):
    """Single-environment implementation for perturbation prediction evolution.

    This environment supports Python execution plus task-specific deterministic
    tools for summaries, baselines, validation, modeling, and final checking.
    """

    def __init__(self, env_config: DictConfig):
        super().__init__()
        self.default_target_layer = str(
            getattr(env_config, "target_layer", "clipped_sign_log10_pval")
        )
        self.default_prediction_layer = str(getattr(env_config, "prediction_layer", "prediction"))
        self.default_reward_metric = str(
            getattr(env_config, "reward_metric", "mean_rowwise_pearson")
        )
        self.require_obs_names = bool(getattr(env_config, "require_obs_names", True))
        self.strict_finite = bool(getattr(env_config, "strict_finite", True))
        self.enable_python_code = bool(getattr(env_config, "enable_python_code", True))
        self.python_code_timeout = int(getattr(env_config, "python_code_timeout", 60))
        self.log_requests = bool(getattr(env_config, "log_requests", False))

        tool_config = {
            "enable_python_code": self.enable_python_code,
            "enable_local_rag": False,
            "python_code_timeout": self.python_code_timeout,
            "rag_cfg": None,
        }
        self.tool_group = InformalMathToolGroup(
            log_requests=self.log_requests,
            tool_config=tool_config,
        )
        self.init_tool_groups([self.tool_group])

    def reset(self, extras: Optional[Dict[str, Any]] = None) -> None:
        extras = extras or {}
        required = ["question", "train_h5ad", "test_h5ad", "id_map_csv"]
        missing = [key for key in required if not extras.get(key)]
        if missing:
            raise ValueError(f"Missing required perturbation prediction extras: {missing}")

        self.question = extras["question"]
        self.train_h5ad = extras["train_h5ad"]
        self.test_h5ad = extras["test_h5ad"]
        self.id_map_csv = extras["id_map_csv"]
        self.dataset_summary_path = extras.get("dataset_summary_path", "")
        self.output_dir = extras.get("output_dir", "")
        self.target_layer = extras.get("target_layer", self.default_target_layer)
        self.prediction_layer = extras.get("prediction_layer", self.default_prediction_layer)
        self.reward_metric = extras.get("reward_metric", self.default_reward_metric)
        self.require_obs_names = bool(extras.get("require_obs_names", self.require_obs_names))
        self.strict_finite = bool(extras.get("strict_finite", self.strict_finite))
        self.max_steps = int(extras.get("max_steps", 3))
        self.data_source = extras.get("data_source", "openproblems/perturbation_prediction")
        self.policy_solution = extras.get("policy_solution", None)

        self.n_train_obs = int(extras.get("n_train_obs", 0) or 0)
        self.n_test_obs = int(extras.get("n_test_obs", 0) or 0)
        self.n_genes = int(extras.get("n_genes", 0) or 0)
        self.use_debug = bool(extras.get("use_debug", False))

        self.chat_history: ConversationType = []
        self.done = False
        self.done_reason: Optional[str] = None
        self.turns = 0
        self._last_check_result: Optional[PerturbationPredictionResult] = None
        # Reward fallback: track the best valid checker result seen during
        # intermediate tool calls (perturbation_baseline / perturbation_model /
        # perturbation_prediction_check). If the final <answer> step fails or
        # is missing, _get_reward uses this as a safety net so a productive
        # earlier stage is not wasted.
        self._best_intermediate_result: Optional[Dict[str, Any]] = None
        self._reward_source: str = "none"

    def _history_text(self) -> str:
        return "".join([str(item.get("text_actions") or item.get("content") or "") for item in self.chat_history])

    def _run_checker(self, solution: Any) -> PerturbationPredictionResult:
        result = check_perturbation_prediction(
            solution,
            train_h5ad=self.train_h5ad,
            test_h5ad=self.test_h5ad,
            id_map_csv=self.id_map_csv,
            target_layer=self.target_layer,
            prediction_layer=self.prediction_layer,
            reward_metric=self.reward_metric,
            require_obs_names=self.require_obs_names,
            strict_finite=self.strict_finite,
        )
        self._last_check_result = result
        return result

    def _record_intermediate_result(self, payload: Any) -> None:
        """Stash the best valid checker result from intermediate tool calls."""
        if isinstance(payload, PerturbationPredictionResult):
            data = payload.to_dict()
        elif isinstance(payload, dict):
            data = payload
        else:
            return
        if not data.get("valid"):
            return
        if not data.get("prediction_file"):
            return
        score = float(data.get("score", 0.0) or 0.0)
        if score <= 0:
            return
        if self._best_intermediate_result is None:
            self._best_intermediate_result = data
            return
        cur = float(self._best_intermediate_result.get("score", 0.0) or 0.0)
        if score > cur:
            self._best_intermediate_result = data

    def _build_result_from_dict(self, data: Dict[str, Any]) -> PerturbationPredictionResult:
        return PerturbationPredictionResult(
            valid=bool(data.get("valid", False)),
            score=float(data.get("score", 0.0) or 0.0),
            reward_metric=str(data.get("reward_metric", self.reward_metric)),
            metrics=dict(data.get("metrics", {})),
            prediction_file=str(data.get("prediction_file", "")),
            n_obs=int(data.get("n_obs", 0) or 0),
            n_vars=int(data.get("n_vars", 0) or 0),
            expected_n_obs=int(data.get("expected_n_obs", 0) or 0),
            expected_n_vars=int(data.get("expected_n_vars", 0) or 0),
            prediction_layer=str(data.get("prediction_layer", self.prediction_layer)),
            target_layer=str(data.get("target_layer", self.target_layer)),
            violations=list(data.get("violations", [])),
            warnings=list(data.get("warnings", [])),
        )

    def _get_reward(self, done: bool) -> float:
        """Reward priority:
        1. If the final action is <answer>, run the checker on history. If
           that yields a valid score, use it.
        2. Otherwise (and also as a tiebreaker), fall back to the best valid
           intermediate checker result observed during this episode. This
           protects against stage 3 mistakes that would otherwise discard a
           perfectly good Stage 2 prediction.
        The prompt still strongly encourages <answer>; this is purely a
        safety net at reward-computation time.
        """
        self._reward_source = "none"
        if not done:
            return 0.0

        answer_result: Optional[PerturbationPredictionResult] = None
        if self.done_reason == "answer":
            answer_result = self._run_checker(self._history_text())
            self._record_intermediate_result(answer_result)

        answer_score = (
            float(answer_result.score)
            if answer_result is not None and answer_result.valid
            else -1.0
        )
        fallback_score = -1.0
        if (
            isinstance(self._best_intermediate_result, dict)
            and self._best_intermediate_result.get("valid")
        ):
            fallback_score = float(
                self._best_intermediate_result.get("score", 0.0) or 0.0
            )

        if answer_score >= fallback_score and answer_score >= 0:
            self._last_check_result = answer_result
            self._reward_source = "answer"
            return answer_score
        if fallback_score >= 0:
            self._last_check_result = self._build_result_from_dict(
                self._best_intermediate_result
            )
            self._reward_source = "fallback_intermediate"
            return fallback_score

        if answer_result is not None:
            self._last_check_result = answer_result
        return 0.0

    def _is_done(self, action: str) -> bool:
        self.done_reason = None
        if not action or not str(action).strip():
            self.done_reason = "empty_action"
            return True
        if "<answer>" in action and "</answer>" in action:
            self.done_reason = "answer"
            return True
        if "<report>" in action and "</report>" in action:
            self.done_reason = "report"
            return True
        if self.turns >= self.max_steps:
            self.done_reason = "max_steps"
            return True
        return False

    def _execute_perturbation_prediction_check(
        self,
        tool_input: str,
    ) -> Tuple[str, PerturbationPredictionResult]:
        result = self._run_checker(tool_input or "")
        self._record_intermediate_result(result)
        response = "\n<tool_response>" + format_checker_report(result) + "</tool_response>\n"
        return response, result

    def _execute_python_code(self, tool_input: str) -> Tuple[str, Dict[str, Any]]:
        tool_output = super()._execute_tool(
            "InformalMathToolGroup",
            "python_code",
            {"code": tool_input or ""},
        )
        text_result = tool_output.get("text_result", "")
        response = "\n<tool_response>" + text_result + "</tool_response>\n"
        return response, tool_output

    def _auto_check_python_output(self, observation: str, tool_info: Dict[str, Any]) -> None:
        """After python_code executes, scan output_dir for .h5ad files and
        auto-run the checker on the most recent one. This bridges free-form
        code to the checker pipeline without requiring a second action step.

        Mutates tool_info in-place to add checker_result if a valid file is
        found. Also appends checker feedback to the observation so the model
        (and memory) can see the score.
        """
        from pathlib import Path
        import os

        out_dir = Path(self.output_dir).expanduser().resolve()
        if not out_dir.exists():
            return

        # Find .h5ad files modified in the last 60 seconds (i.e. just created)
        import time
        now = time.time()
        candidates = []
        for f in out_dir.glob("*.h5ad"):
            if now - os.path.getmtime(f) < 60:
                candidates.append(f)

        if not candidates:
            return

        # Pick the most recently modified file
        best_file = max(candidates, key=lambda f: os.path.getmtime(f))
        prediction_file = str(best_file)

        # Run checker
        result = self._run_checker({"prediction_file": prediction_file})
        self._record_intermediate_result(result)

        # Enrich tool_info with checker result
        tool_info["checker_result"] = result.to_dict()
        tool_info["score"] = result.score
        tool_info["valid"] = result.valid
        tool_info["prediction_file"] = prediction_file
        tool_info["result"] = {
            "status": "success" if result.valid else "invalid",
            "tool_name": "python_code_auto_check",
            "prediction_file": prediction_file,
            "method_name": "python_code",
            "checker_result": result.to_dict(),
        }

    def _common_tool_kwargs(self) -> Dict[str, Any]:
        return {
            "train_h5ad": self.train_h5ad,
            "test_h5ad": self.test_h5ad,
            "id_map_csv": self.id_map_csv,
            "output_dir": self.output_dir,
            "target_layer": self.target_layer,
            "prediction_layer": self.prediction_layer,
            "reward_metric": self.reward_metric,
            "require_obs_names": self.require_obs_names,
            "strict_finite": self.strict_finite,
        }

    def _execute_json_tool(self, tool_name: str, tool_input: str) -> Tuple[str, Dict[str, Any]]:
        payload = parse_tool_payload(tool_input)
        common = self._common_tool_kwargs()

        if tool_name == "perturbation_data_summary":
            result = perturbation_data_summary(
                train_h5ad=self.train_h5ad,
                id_map_csv=self.id_map_csv,
                target_layer=self.target_layer,
                dataset_summary_path=self.dataset_summary_path,
                show_examples=int(payload.get("show_examples", 5)),
                show_genes=int(payload.get("show_genes", 10)),
            )
        elif tool_name == "perturbation_baseline":
            result = perturbation_baseline(
                **common,
                method=str(payload.get("method", "additive_mean")),
                output_name=str(payload.get("output_name", "")),
                run_checker=bool(payload.get("run_checker", False)),
            )
        elif tool_name == "perturbation_validate":
            result = perturbation_validate(
                train_h5ad=self.train_h5ad,
                id_map_csv=self.id_map_csv,
                target_layer=self.target_layer,
                method=str(payload.get("method", "additive_mean")),
                model_type=str(payload.get("model_type", "ridge")),
                alpha=float(payload.get("alpha", 1.0)),
                features=payload.get("features"),
                split_by=str(payload.get("split_by", "random")),
                n_holdout=int(payload.get("n_holdout", 64)),
                seed=int(payload.get("seed", 0)),
                clip_range=payload.get("clip_range", [-4.0, 4.0]),
            )
        elif tool_name == "perturbation_model":
            result = perturbation_model(
                **common,
                model_type=str(payload.get("model_type", "ridge")),
                alpha=float(payload.get("alpha", 1.0)),
                features=payload.get("features"),
                output_name=str(payload.get("output_name", "")),
                clip_range=payload.get("clip_range", [-4.0, 4.0]),
                run_checker=bool(payload.get("run_checker", False)),
            )
        else:
            raise ValueError(f"unknown perturbation prediction tool {tool_name!r}")

        response = "\n<tool_response>" + compact_json(result) + "</tool_response>\n"
        return response, result

    # Tools we accept when an OpenAI-style <tool_call> wrapper routes to them.
    _TOOL_CALL_ROUTABLE = {
        "python_code",
        "perturbation_plan",
        "perturbation_data_summary",
        "perturbation_baseline",
        "perturbation_validate",
        "perturbation_model",
        "perturbation_prediction_check",
    }

    @classmethod
    def _route_tool_call_wrapper(cls, block: str) -> Optional[Tuple[str, str]]:
        """Translate an OpenAI-style <tool_call>{...}</tool_call> body to a
        (tool_name, tool_input_json) pair. Returns None if the block is not
        usable (bad JSON / unknown tool / missing tool_name).

        Qwen3-Instruct is trained on the OpenAI function-calling protocol and
        often wraps tool calls in <tool_call> even when our prompt asks for
        the custom tag. We honor that wrapper as long as the inner JSON
        carries a recognizable tool_name field.
        """
        try:
            payload = json.loads(block)
        except (json.JSONDecodeError, TypeError):
            return None
        if not isinstance(payload, dict):
            return None
        # Accept several common field names model variants may use.
        tool_name = (
            payload.pop("tool_name", None)
            or payload.pop("name", None)
            or payload.pop("function", None)
        )
        if not isinstance(tool_name, str) or tool_name not in cls._TOOL_CALL_ROUTABLE:
            return None
        # OpenAI-style sometimes nests real args under "arguments" or "parameters".
        for nested_key in ("arguments", "parameters", "args"):
            nested = payload.pop(nested_key, None)
            if isinstance(nested, dict):
                # Nested wins; if outer also had user-supplied fields they are
                # discarded (those are usually echo/status fields like
                # {"status": "success"} that the model copied from a tool
                # response in history).
                payload = nested
                break
        # Some models echo back a tool_response status; drop noise.
        for noise in ("status", "tool_response"):
            payload.pop(noise, None)
        return tool_name, json.dumps(payload, ensure_ascii=False)

    def _parse_action(self, action: str) -> List[Tuple[Optional[str], Optional[str]]]:
        tool_calls = []

        if "<python_code>" in action and "</python_code>" in action:
            match = re.search(r"<python_code>(.*?)</python_code>", action, re.DOTALL)
            if match:
                tool_calls.append(("python_code", match.group(1).strip()))

        if "<perturbation_prediction_check>" in action and "</perturbation_prediction_check>" in action:
            match = re.search(
                r"<perturbation_prediction_check>(.*?)</perturbation_prediction_check>",
                action,
                re.DOTALL,
            )
            if match:
                tool_calls.append(("perturbation_prediction_check", match.group(1).strip()))

        for tag in [
            "perturbation_plan",
            "perturbation_data_summary",
            "perturbation_baseline",
            "perturbation_validate",
            "perturbation_model",
        ]:
            if f"<{tag}>" in action and f"</{tag}>" in action:
                match = re.search(f"<{tag}>(.*?)</{tag}>", action, re.DOTALL)
                if match:
                    tool_calls.append((tag, match.group(1).strip()))

        # Fallback: OpenAI-style <tool_call> wrapper. Only consult this when
        # no custom tag matched, so the explicit tag (when present) wins.
        if not tool_calls and "<tool_call>" in action and "</tool_call>" in action:
            match = re.search(r"<tool_call>(.*?)</tool_call>", action, re.DOTALL)
            if match:
                routed = self._route_tool_call_wrapper(match.group(1).strip())
                if routed is not None:
                    tool_calls.append(routed)

        # Fallback: markdown ```python ... ``` code block. The model sometimes
        # copies the prompt template's markdown formatting instead of using
        # <python_code> tags. Treat it as python_code.
        if not tool_calls and "```python" in action:
            match = re.search(r"```python\s*\n(.*?)```", action, re.DOTALL)
            if match:
                tool_calls.append(("python_code", match.group(1).strip()))

        if not tool_calls:
            return [(None, None)]
        return tool_calls

    def step(self, action: str, text_actions: str) -> BaseTextEnvStepOutput:
        self.turns += 1
        self.chat_history.append(
            {
                "role": "assistant",
                "content": action,
                "text_actions": text_actions,
            }
        )

        try:
            tool_calls = self._parse_action(action)
        except Exception as exc:
            raise Exception(f"Error parsing action: {exc}, action: {action}") from exc

        self.done = self._is_done(action)
        reward = self._get_reward(self.done)

        if self.done:
            tool_calling = any(tool_name is not None for tool_name, _ in tool_calls)
            metadata: Dict[str, Any] = {
                "data_source": self.data_source,
                "tool_calling": tool_calling,
                "done_reason": self.done_reason,
            }
            if self.done_reason == "empty_action":
                metadata["is_action_valid"] = 0
            if self._last_check_result is not None:
                metadata["checker_result"] = self._last_check_result.to_dict()
                metadata["score"] = self._last_check_result.score
                metadata["valid"] = self._last_check_result.valid
            metadata["reward_source"] = self._reward_source

            return BaseTextEnvStepOutput(
                observations=[],
                reward=reward,
                done=self.done,
                metadata=metadata,
                postprocessed_action=action,
            )

        observations = []
        tool_infos = []

        for tool_name, tool_input in tool_calls:
            observation = None
            tool_info = None

            if tool_name == "python_code":
                observation, tool_output = self._execute_python_code(tool_input or "")
                tool_info = {
                    "tool_calling": True,
                    "tool_group": "InformalMathToolGroup",
                    "tool_name": "python_code",
                    "tool_input": tool_input,
                    "data_source": self.data_source,
                    "score": tool_output.get("score", 0),
                }

                # Auto-check: after python_code runs, look for a prediction
                # .h5ad file in output_dir. If found, run the checker
                # automatically (same as perturbation_model with run_checker=true).
                # This bridges the gap between free-form code and the checker
                # pipeline — the model doesn't need a second action to verify.
                if self.output_dir:
                    self._auto_check_python_output(observation, tool_info)

            elif tool_name == "perturbation_prediction_check":
                observation, result = self._execute_perturbation_prediction_check(tool_input or "")
                tool_info = {
                    "tool_calling": True,
                    "tool_group": "PerturbationPredictionEvolvingEnv",
                    "tool_name": "perturbation_prediction_check",
                    "tool_input": tool_input,
                    "score": result.score,
                    "valid": result.valid,
                    "metrics": result.metrics,
                    "data_source": self.data_source,
                    "checker_result": result.to_dict(),
                }

            elif tool_name in {
                "perturbation_plan",
                "perturbation_data_summary",
                "perturbation_baseline",
                "perturbation_validate",
                "perturbation_model",
            }:
                try:
                    if tool_name == "perturbation_plan":
                        result = {
                            "status": "success",
                            "tool_name": "perturbation_plan",
                            "plan": parse_tool_payload(tool_input or ""),
                            "notes": "Plan recorded for the staged evolution round; no model was trained or checked.",
                        }
                        observation = "\n<tool_response>" + compact_json(result) + "</tool_response>\n"
                    else:
                        observation, result = self._execute_json_tool(tool_name, tool_input or "")
                    tool_info = {
                        "tool_calling": True,
                        "tool_group": "PerturbationPredictionEvolvingEnv",
                        "tool_name": tool_name,
                        "tool_input": tool_input,
                        "result": result,
                        "data_source": self.data_source,
                    }
                    checker_result = result.get("checker_result") if isinstance(result, dict) else None
                    if isinstance(checker_result, dict):
                        tool_info["checker_result"] = checker_result
                        tool_info["score"] = checker_result.get("score", 0.0)
                        tool_info["valid"] = checker_result.get("valid", False)
                        self._record_intermediate_result(checker_result)
                except Exception as exc:
                    result = {
                        "status": "error",
                        "tool_name": tool_name,
                        "error": str(exc),
                    }
                    observation = "\n<tool_response>" + compact_json(result) + "</tool_response>\n"
                    tool_info = {
                        "tool_calling": True,
                        "tool_group": "PerturbationPredictionEvolvingEnv",
                        "tool_name": tool_name,
                        "tool_input": tool_input,
                        "result": result,
                        "data_source": self.data_source,
                        "score": 0,
                        "valid": False,
                    }

            if observation:
                new_obs = {
                    "role": "user",
                    "content": observation,
                    "text_actions": text_actions,
                }
                self.chat_history.append(new_obs)
            else:
                new_obs = None

            if tool_info is None:
                tool_info = {
                    "tool_calling": False,
                    "tool_group": "PerturbationPredictionEvolvingEnv",
                    "tool_name": None,
                    "tool_input": None,
                    "data_source": self.data_source,
                }

            observations.append(new_obs)
            tool_infos.append(tool_info)

        return BaseTextEnvStepOutput(
            observations=observations,
            reward=reward,
            done=self.done,
            metadata=tool_infos,
            postprocessed_action=action,
        )
