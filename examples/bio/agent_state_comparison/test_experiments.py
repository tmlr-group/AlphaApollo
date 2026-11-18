"""Constructed offline regression tests; no GPU, external API, or TEST labels."""

import json
import tempfile
import threading
import unittest
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
from agent_prompt import agent_interface, episode_tools, system_prompt
from experiment_config import Agent, chat_completions_url, load_recipe, validate_scores
from export_readout import convert_head
from run_experiment import (
    ToolBudget,
    execute_attempt,
    reserve_final_turn,
    reserve_input_tokens,
    run_episode,
    state_observation,
)

ROOT = Path(__file__).parent


def save_lock(path, value):
    """Register both fixture files from known values before invoking the grader."""
    value.setdefault("content_version", 1)
    value.setdefault("capture_revision", "c" * 32)
    preflight = path.parent / "preflight.json"
    if preflight.exists():
        value.setdefault("preflight_content", json.loads(preflight.read_text()))
    for entry in value.get("episodes", []):
        if isinstance(entry, dict) and "directory" in entry:
            folder = path.parent / "episodes" / entry["directory"]
            entry.setdefault("receipt_content", json.loads((folder / "receipt.json").read_text()))
            entry.setdefault("scores_content", json.loads((folder / "scores.json").read_text()))
    payload = json.dumps(value, allow_nan=False, indent=2)
    path.write_text(payload)
    path.with_name("predictions.reference.json").write_text(payload)


def admitted_unit(unit):
    """Constructed admission stand-in for tests that replace the entire asset loader."""
    payload = b'{"constructed": "already-admitted-by-mocked-asset-loader"}'
    unit.update(
        precheck_decision_bytes=payload,
        readout_precheck={
            "path": f"readout-prechecks/{unit['unit_id']}.json",
            "decision": json.loads(payload),
        },
    )
    return unit


class ExperimentContracts(unittest.TestCase):
    def setUp(self):
        self.recipe = load_recipe(ROOT / "k562.yaml")

    def test_final_turn_is_reserved_before_exploration_exhausts_tokens(self):
        self.assertFalse(reserve_final_turn(20000, 8000, 80000))
        self.assertTrue(reserve_final_turn(28000, 8000, 50000))

    def test_token_reservation_keeps_settled_prefix_and_bounds_new_evidence(self):
        messages = [{"role": "user", "content": "x" * 20000}]
        tools = [{"function": {"description": "x" * 10000}}]
        first = reserve_input_tokens(messages, tools)
        messages.append({"role": "tool", "content": "new biological evidence"})
        incremental = reserve_input_tokens(messages, tools, 4000, 1)
        self.assertGreater(first, 30000)
        self.assertLess(incremental, 6000)
        self.assertGreater(incremental, 4000)
        messages[-1]["content"] += "x" * 8000
        self.assertEqual(reserve_input_tokens(messages, tools, 4000, 1), incremental + 8000)

    def test_full_recipe_sizes(self):
        self.assertEqual(self.recipe.episodes, 100)
        self.assertEqual(load_recipe(ROOT / "four_cells.yaml").episodes, 400)

    def test_executor_uses_only_supported_state_candidates_in_budget_and_tsv(self):
        from run_experiment import make_executor

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            prediction = root / "training.h5ad"
            prediction.write_bytes(b"constructed-training-artifact-not-evaluated")
            unit = {
                "candidates": ["A", "B", "C"],
                "state_candidates": ["A", "C"],
                "public_train": ["TRAIN"],
                "gpu": "0",
                "files": {"train_prediction": prediction, "basal": root / "basal.h5ad"},
                "readout": {"mappings": {"H": {"constructed": True}}},
                "model": SimpleNamespace(
                    binding=SimpleNamespace(checkpoint_sha256="a" * 64, model_dump=lambda **kw: {})
                ),
                "task": SimpleNamespace(package=SimpleNamespace(upstream_revision="constructed")),
                "analysis": SimpleNamespace(
                    image="constructed",
                    candidate_column="gene",
                    cell_context_column="cell_line",
                    control_label="control",
                    max_result_bytes=1024,
                    pathway_profile={
                        "revision": "constructed",
                        "gene_sets": {"P": ["G1"]},
                        "universe_gene_ids": ["G1", "G2"],
                        "genes_per_direction": 1,
                        "min_overlap": 1,
                    },
                ),
            }
            with (
                patch("alphaapollo.domains.bio.tools.create_analysis_sandbox_suite"),
                patch("alphaapollo.domains.bio.tools.create_response_matrix_sandbox"),
                patch("alphaapollo.domains.bio.tools.database_retrieval.DatabaseRetriever"),
                patch(
                    "alphaapollo.domains.bio.tools.scientific.BioScientificToolExecutor"
                ) as factory,
                patch("examples.bio.adaptive_vc.AdaptiveVCPredictor") as predictor,
            ):
                _, ledger, _, _ = make_executor(
                    self.recipe,
                    unit,
                    "H",
                    "agent_state",
                    ["constructed"],
                    root,
                    threading.Lock(),
                    None,
                )
            snapshot = ledger.snapshot()
            self.assertEqual(snapshot["budget"]["remaining_candidate_cells"], 2 * 64 + 10 * 5 * 64)
            with self.assertRaisesRegex(ValueError, "unique frozen candidates"):
                ledger.reserve("unsupported", ["B"])
            self.assertEqual(
                (root / "candidates.tsv").read_text().splitlines(),
                ["perturbation\tnum_cells", "A\t64", "C\t64"],
            )
            self.assertEqual(factory.call_args.kwargs["ranking_candidate_ids"], ["A", "C"])
            self.assertEqual(predictor.call_args.kwargs["candidate_tsv"], root / "candidates.tsv")

    def test_api_base_preserves_provider_prefix_and_normalizes_trailing_slash(self):
        for base, endpoint in (
            ("https://api.provider.test/v1/", "https://api.provider.test/v1/chat/completions"),
            ("https://gateway.test/team/api", "https://gateway.test/team/api/chat/completions"),
            ("http://localhost:8000/v1", "http://localhost:8000/v1/chat/completions"),
        ):
            with self.subTest(base=base):
                self.assertEqual(chat_completions_url(base), endpoint)
        for base in (
            "not-a-url",
            "ftp://api.test",
            "https://key@api.test/v1",
            "https://api.test/v1?key=secret",
            "https://api.test/#fragment",
            "https://api.test/v1/chat/completions",
            "https://api.test:99999/v1",
        ):
            with self.subTest(base=base), self.assertRaises(ValueError):
                chat_completions_url(base)

    def test_provider_options_cannot_override_tool_or_token_contract(self):
        for field in (
            "model",
            "messages",
            "tools",
            "tool_choice",
            "stream",
            "n",
            "max_tokens",
            "max_completion_tokens",
            "max_output_tokens",
        ):
            raw = self.recipe.agent.model_dump()
            raw["request_options"] = {field: 123}
            with self.subTest(field=field), self.assertRaises(ValueError):
                Agent.model_validate(raw)
        raw = self.recipe.agent.model_dump()
        raw["request_options"] = {"temperature": float("nan")}
        with self.assertRaises(ValueError):
            Agent.model_validate(raw)

    def test_candidates_cannot_be_shrunk(self):
        from experiment_config import Recipe

        raw = self.recipe.model_dump()
        raw["dataset"]["candidates"] = "first_50_genes"
        with self.assertRaises(ValueError):
            Recipe.model_validate(raw)

    def test_failure_and_cache_hit_each_consume_an_attempt(self):
        executor = SimpleNamespace(
            execute=lambda *args: SimpleNamespace(exit_code=1, stdout="{}", stderr="failed")
        )
        budget = ToolBudget(50)
        request = SimpleNamespace(
            tool_id="bio_database_retrieve", arguments={"candidate_ids": ["A"]}
        )
        for _ in range(50):
            _, code = execute_attempt(
                executor, request, None, budget, self.recipe, ["A"], {request.tool_id}
            )
            self.assertEqual(code, 1)
        self.assertEqual(budget.used, 50)
        with self.assertRaises(ValueError):
            execute_attempt(executor, request, None, budget, self.recipe, ["A"], {request.tool_id})

    def test_agent_only_rejects_state_before_backend_and_counts_attempt(self):
        def never(*args):
            raise AssertionError("STATE must not execute")

        budget = ToolBudget(50)
        request = SimpleNamespace(tool_id="state_predict", arguments={"candidate_ids": ["A"]})
        _, code = execute_attempt(
            SimpleNamespace(execute=never),
            request,
            None,
            budget,
            self.recipe,
            ["A"],
            set(),
        )
        self.assertEqual((code, budget.used), (2, 1))

    def test_append_width_cannot_exceed_five(self):
        def never(*args):
            raise AssertionError("invalid append must not execute")

        request = SimpleNamespace(
            tool_id="state_predict", arguments={"candidate_ids": list("ABCDEF")}
        )
        budget = ToolBudget(50)
        _, code = execute_attempt(
            SimpleNamespace(execute=never),
            request,
            None,
            budget,
            self.recipe,
            list("ABCDEF"),
            {request.tool_id},
        )
        self.assertEqual((code, budget.used), (2, 1))

    def test_malformed_candidate_ids_return_counted_errors_before_backend(self):
        from alphaapollo.tool_execution import ToolRequest

        def never(*args):
            raise AssertionError("malformed candidate IDs must not reach a backend")

        for name in ("state_predict", "bio_database_retrieve"):
            for ids in ([{"gene": "A"}], [["A"]], ["A", {}], [None], [True], [1]):
                with self.subTest(tool=name, ids=ids):
                    budget = ToolBudget(50)
                    request = ToolRequest(
                        call_id="constructed", tool_id=name, arguments={"candidate_ids": ids}
                    )
                    output, code = execute_attempt(
                        SimpleNamespace(execute=never),
                        request,
                        None,
                        budget,
                        self.recipe,
                        ["A"],
                        {name},
                    )
                    self.assertEqual((code, budget.used), (2, 1))
                    self.assertIn("error", output)

    def test_consumed_test_scope_blocks_preflight_and_inference_without_claiming(self):
        import importlib.util
        import sys
        from dataclasses import replace

        import yaml
        from alphadiana.data_preprocess.bio.perturbhd.contracts import PerturbHDEvaluatorBinding
        from alphadiana.data_preprocess.bio.perturbhd.evaluator import build_final_evaluator
        from alphadiana.scorer.bio import load_packaged_bio_grading_config
        from experiment_config import sha

        from alphaapollo.domains.bio.tools.database_retrieval import (
            DatabaseRetrievalConfig,
        )

        fixture_path = (
            ROOT.parents[2] / "tests/contracts/diana_compatibility/bio/perturbhd/test_runtime.py"
        )
        spec = importlib.util.spec_from_file_location("paired_native_task_fixture", fixture_path)
        native = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(native)
        grading = load_packaged_bio_grading_config()
        binding = PerturbHDEvaluatorBinding(
            evaluator_contract_digest=native.SHA_A,
            grading_config_digest=grading.digest,
            image_reference=native.IMAGE,
        )
        ident = "replogle_k562_essential_full-seed1"
        task = replace(native._task(binding), unit_id=ident)
        recipe = self.recipe.model_dump()
        recipe["agent"]["model"] = "constructed-provider-model"
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            evaluator_path = (
                base / "freeze/units" / ident / "private/evaluator-image/evaluator_binding.json"
            )
            evaluator_path.parent.mkdir(parents=True)
            native._write_binding(evaluator_path, binding)
            evaluator = build_final_evaluator(task, evaluator_path, base / "ledger", config=grading)
            evaluator.ledger.claim(evaluator.scope)
            claim = next((base / "ledger").glob("*.consumed.json"))
            original_claim = claim.read_bytes()
            DatabaseRetrievalConfig(
                cache_dir=str(base / "database"),
                mode="replay",
                sources={source: {} for source in self.recipe.database.sources},
            ).client()
            snapshot = {
                "cache": {
                    "path": "database/retrieval.sqlite3",
                    "sha256": sha(base / "database/retrieval.sqlite3"),
                },
                "sources": self.recipe.database.sources,
                "species": 9606,
            }
            (base / "snapshot.yaml").write_text(yaml.safe_dump(snapshot))
            unit = {
                "model_id": "constructed-state",
                "gpu": "0",
                **{
                    name: {}
                    for name in (
                        "basal",
                        "readout",
                        "train_examples",
                        "train_prediction",
                        "analysis",
                        "precheck_spec",
                        "precheck_decision",
                    )
                },
            }
            (base / "units.yaml").write_text(yaml.safe_dump({"K562": unit}))
            runtime = {
                "freeze_root": "freeze",
                "bindings_root": "bindings",
                "review_inventory": "inventory.json",
                "unit_assets": "units.yaml",
                "database_snapshot": {
                    "path": "snapshot.yaml",
                    "sha256": sha(base / "snapshot.yaml"),
                },
                "evaluator_ledger_root": "ledger",
                "api_base": "https://constructed.test/v1",
                "api_key_env": "LLM_API_KEY",
            }
            (base / "runtime.yaml").write_text(yaml.safe_dump(runtime))
            (base / "recipe.yaml").write_text(yaml.safe_dump(recipe))
            for stage in ("preflight", "infer"):
                argv = [
                    "run_experiment",
                    "--config",
                    str(base / "recipe.yaml"),
                    "--runtime",
                    str(base / "runtime.yaml"),
                    "--out",
                    str(base / stage),
                ]
                if stage == "preflight":
                    argv.append("--preflight")
                with (
                    self.subTest(stage=stage),
                    patch.object(sys, "argv", argv),
                    patch(
                        "alphadiana.data_preprocess.bio.perturbhd.dataloader.load_perturbhd_tasks",
                        return_value=(task,),
                    ),
                    patch(
                        "alphaapollo.domains.bio.runtime.state_eligibility.load_reviewed_state_models",
                        return_value=(
                            SimpleNamespace(model_spec=SimpleNamespace(id="constructed-state")),
                        ),
                    ),
                    patch(
                        "alphaapollo.domains.bio.runtime.state_eligibility.assess_state_eligibility",
                        return_value=SimpleNamespace(status="eligible", reason="constructed"),
                    ),
                    patch("run_experiment.urlopen") as api,
                    patch("run_experiment.make_executor") as executor,
                ):
                    from run_experiment import main

                    with self.assertRaisesRegex(
                        ValueError, "protected TEST scope already consumed"
                    ):
                        main()
                    api.assert_not_called()
                    executor.assert_not_called()
                    self.assertEqual(
                        json.loads((base / stage / "admission.json").read_text())["status"],
                        "rejected",
                    )
                    self.assertEqual(claim.read_bytes(), original_claim)
                    self.assertEqual(len(list((base / "ledger").glob("*.consumed.json"))), 1)

    def test_declared_recipe_limits_reject_invalid_calls_before_backend(self):
        from alphaapollo.domains.bio.tools.scientific import BIO_TOOL_SPECS
        from alphaapollo.tool_execution import ToolRequest
        from alphaapollo.tool_execution.tools import ToolCatalog, ToolSpec

        allowed = self.recipe.tools.common + self.recipe.tools.state_extra
        canonical = ToolCatalog(s for s in BIO_TOOL_SPECS if s.tool_id in allowed)
        declarations = episode_tools(canonical, self.recipe)
        narrowed = ToolCatalog(
            ToolSpec(
                tool_id=t["function"]["name"],
                description=t["function"]["description"],
                parameters=t["function"]["parameters"],
            )
            for t in declarations
        )
        cases = [
            ("state_predict", {"candidate_ids": list("ABCDE")}, True),
            ("state_predict", {"candidate_ids": list("ABCDEF")}, False),
            (
                "differential_expression",
                {"response_manifest_artifact_id": "manifest", "top_n": 5},
                True,
            ),
            (
                "differential_expression",
                {"response_manifest_artifact_id": "manifest", "top_n": 6},
                False,
            ),
            (
                "differential_expression",
                {"response_manifest_artifact_id": "manifest"},
                False,
            ),
            (
                "pathway_enrich",
                {"differential_expression_artifact_id": "DE", "top_n": 5},
                True,
            ),
            (
                "pathway_enrich",
                {"differential_expression_artifact_id": "DE", "top_n": 6},
                False,
            ),
            (
                "bio_database_retrieve",
                {
                    "candidate_ids": ["A"],
                    "sources": ["go"],
                    "max_records_per_candidate": 5,
                },
                True,
            ),
            (
                "bio_database_retrieve",
                {"candidate_ids": ["A"], "sources": ["kegg"]},
                False,
            ),
            (
                "bio_database_retrieve",
                {"candidate_ids": ["A"], "max_records_per_candidate": 4},
                False,
            ),
        ]
        for name, arguments, valid in cases:
            with self.subTest(tool=name, arguments=arguments):
                request = ToolRequest(call_id="constructed", tool_id=name, arguments=arguments)
                self.assertEqual(isinstance(narrowed.resolve(request), ToolSpec), valid)
        # Narrowing the experiment must not mutate shared schemas or API defaults.
        self.assertEqual(
            canonical.get("differential_expression").parameters["properties"]["top_n"]["maximum"],
            500,
        )
        self.assertNotIn(
            "maxItems",
            canonical.get("state_predict").parameters["properties"]["candidate_ids"],
        )

    def test_snapshot_record_limit_is_enforced_before_retrieval(self):
        def never(*args):
            raise AssertionError("an unprepared query must not reach the snapshot")

        budget = ToolBudget(50)
        request = SimpleNamespace(
            tool_id="bio_database_retrieve",
            arguments={"candidate_ids": ["A"], "max_records_per_candidate": 4},
        )
        _, code = execute_attempt(
            SimpleNamespace(execute=never),
            request,
            None,
            budget,
            self.recipe,
            ["A"],
            {request.tool_id},
        )
        self.assertEqual((code, budget.used), (2, 1))

    def test_missing_or_nonfinite_final_scores_fail(self):
        for scores in ({"A": 1}, {"A": float("nan"), "B": 2}, {"A": True, "B": 2}):
            with self.assertRaises(ValueError):
                validate_scores(scores, ["A", "B"])

    def test_existing_head_conversion_preserves_predictions(self):
        head = {
            "x_mean": np.array([2.0, 3.0]),
            "x_scale": np.array([4.0, 5.0]),
            "coefficients": np.array([[7.0, 11.0]]),
            "intercept": np.array([13.0]),
        }
        mappings = convert_head(
            head,
            {"gene_ids": ["G2", "G1"], "phenotype_ids": ["H"]},
            ["G1", "G2", "unused"],
        )
        x = np.array([17.0, 19.0])
        expected = ((x - head["x_mean"]) / head["x_scale"]) @ head["coefficients"][0] + 13.0
        projected = (
            np.array([19.0, 17.0, 999.0]) @ mappings["H"]["coefficients"]
            + mappings["H"]["intercept"]
        )
        self.assertAlmostEqual(expected, projected)

    def test_full_scout_projection_preserves_every_effect(self):
        effects = {f"GENE{i}": i / 1000 for i in range(502)}
        data = {
            "effects": effects,
            "remaining_budget": {"remaining_state_calls": 10},
            "cumulative_evidence": {
                gene: {"effect_mean": value, "observations": 1} for gene, value in effects.items()
            },
            "response_manifest_artifact_id": "manifest",
        }
        projected = state_observation(json.dumps({"result": data}), scout=True)
        self.assertEqual(projected["effects"], effects)
        self.assertNotIn("cumulative_evidence", projected)
        self.assertEqual(projected["response_manifest_artifact_id"], "manifest")

    def test_complete_episode_persists_finite_scores_without_state(self):
        from alphaapollo.domains.bio.tools.scientific import BIO_TOOL_SPECS
        from alphaapollo.tool_execution.tools import ToolCatalog

        catalog = ToolCatalog(s for s in BIO_TOOL_SPECS if s.tool_id == "bio_database_retrieve")
        executor = SimpleNamespace(catalog=catalog)
        unit = {
            "unit_id": "constructed",
            "cell": "K562",
            "candidates": ["A", "B"],
            "examples": {"H": [{"pert": "TRAIN_A", "mean_diff": 0.2}]},
        }
        result = {
            "usage": {
                "prompt_tokens": 100,
                "completion_tokens": 50,
                "total_tokens": 150,
            },
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": '{"scores":{"A":1,"B":2}}',
                    },
                }
            ],
        }
        self.recipe.agent = Agent.model_validate(
            {
                **self.recipe.agent.model_dump(),
                "model": "provider-model-123",
                "output_token_field": "max_completion_tokens",
                "request_options": {"reasoning_effort": "low", "temperature": 0.1},
            }
        )
        sent = []
        endpoints = []

        def api(request, **kwargs):
            sent.append(json.loads(request.data))
            endpoints.append(request.full_url)
            return BytesIO(json.dumps(result).encode())

        with (
            tempfile.TemporaryDirectory() as temp,
            patch(
                "run_experiment.make_executor",
                return_value=(
                    executor,
                    None,
                    "train-manifest",
                    {"bio_database_retrieve"},
                ),
            ),
            patch("run_experiment.urlopen", side_effect=api),
            patch("run_experiment.reserve_final_turn", return_value=True),
        ):
            entry = run_episode(
                self.recipe,
                {"api_base": "https://gateway.provider.test/v1/", "db_config": None},
                unit,
                "H",
                "agent_only",
                Path(temp),
                threading.Lock(),
                threading.Semaphore(1),
                "constructed-not-a-credential",
            )
            receipt = json.loads(
                (Path(temp) / "episodes" / entry["directory"] / "receipt.json").read_text()
            )
            self.assertEqual(receipt["status"], "completed")
            self.assertEqual(receipt["total_tokens"], 150)
            self.assertIsNone(receipt["state_ledger"])
            model_input = json.loads(
                (Path(temp) / "episodes" / entry["directory"] / "model-input.json").read_text()
            )
            self.assertEqual([m["role"] for m in model_input["messages"]], ["system", "user"])
            self.assertEqual(
                model_input["messages"][0]["content"],
                system_prompt(self.recipe, state_enabled=False),
            )
            self.assertNotIn("instructions", json.loads(model_input["messages"][1]["content"]))
            folder = Path(temp) / "episodes" / entry["directory"]
            request = json.loads((folder / "request-0.json").read_text())
            self.assertEqual(request, sent[0])
            self.assertEqual(endpoints, ["https://gateway.provider.test/v1/chat/completions"])
            self.assertEqual(request["model"], "provider-model-123")
            self.assertEqual(request["reasoning_effort"], "low")
            self.assertEqual(request["temperature"], 0.1)
            self.assertEqual(request["max_completion_tokens"], self.recipe.agent.max_output_tokens)
            self.assertNotIn("max_tokens", request)
            self.assertNotIn("thinking", request)
            self.assertEqual(request["tool_choice"], "none")
            self.assertEqual(request["messages"][-1]["role"], "user")
            self.assertIn("Exploration is complete", request["messages"][-1]["content"])
            messages = json.loads((folder / "messages.json").read_text())
            self.assertEqual(messages, request["messages"] + [result["choices"][0]["message"]])
            self.assertEqual(json.loads((folder / "api-0.raw").read_bytes()), result)
            self.assertNotIn(
                "constructed-not-a-credential", (folder / "request-0.json").read_text()
            )

    def test_episode_accepts_model_chosen_tool_order(self):
        from alphaapollo.domains.bio.tools.scientific import BIO_TOOL_SPECS
        from alphaapollo.tool_execution.tools import ToolCatalog

        selected = ["artifact_get", "bio_database_retrieve"]
        catalog = ToolCatalog(s for s in BIO_TOOL_SPECS if s.tool_id in selected)
        executed = []

        def execute(request, context):
            executed.append(request.tool_id)
            return SimpleNamespace(exit_code=0, stdout="{}", stderr="")

        executor = SimpleNamespace(catalog=catalog, execute=execute)
        unit = {
            "unit_id": "constructed",
            "cell": "K562",
            "candidates": ["A", "B"],
            "examples": {"H": []},
        }
        # Two deliberately different orders, both within the same research policy.
        for order, batched in (
            (selected, False),
            (list(reversed(selected)), False),
            (selected, True),
        ):
            responses = []
            for i, name in enumerate(order):
                args = (
                    {"artifact_id": "train-manifest"}
                    if name == "artifact_get"
                    else {"candidate_ids": ["A"]}
                )
                responses.append(
                    {
                        "usage": {"total_tokens": 100},
                        "choices": [
                            {
                                "message": {
                                    "role": "assistant",
                                    "reasoning_content": "constructed",
                                    "content": None,
                                    "tool_calls": [
                                        {
                                            "id": str(i),
                                            "type": "function",
                                            "function": {
                                                "name": name,
                                                "arguments": json.dumps(args),
                                            },
                                        }
                                    ],
                                }
                            }
                        ],
                    }
                )
            if batched:
                responses[0]["choices"][0]["message"]["tool_calls"].extend(
                    responses[1]["choices"][0]["message"]["tool_calls"]
                )
                responses.pop(1)
            responses.append(
                {
                    "usage": {"total_tokens": 100},
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {
                                "role": "assistant",
                                "content": '{"scores":{"A":1,"B":2}}',
                            },
                        }
                    ],
                }
            )
            sent = []

            def api(request, sent=sent, responses=responses, **kwargs):
                sent.append(json.loads(request.data))
                return BytesIO(json.dumps(responses[len(sent) - 1]).encode())

            executed.clear()
            with (
                tempfile.TemporaryDirectory() as temp,
                patch(
                    "run_experiment.make_executor",
                    return_value=(executor, None, "train-manifest", set(selected)),
                ),
                patch("run_experiment.urlopen", side_effect=api),
            ):
                entry = run_episode(
                    self.recipe,
                    {"api_base": "https://api.provider.test/v1", "db_config": None},
                    unit,
                    "H",
                    "agent_only",
                    Path(temp),
                    threading.Lock(),
                    threading.Semaphore(1),
                    "constructed-not-a-credential",
                )
                folder = Path(temp) / "episodes" / entry["directory"]
                for turn, request in enumerate(sent):
                    self.assertNotIn("thinking", request)
                    self.assertNotIn("reasoning_effort", request)
                    self.assertIn("max_tokens", request)
                    self.assertEqual(
                        json.loads((folder / f"request-{turn}.json").read_text()), request
                    )
                    self.assertEqual(
                        json.loads((folder / f"api-{turn}.json").read_text()), responses[turn]
                    )
                messages = json.loads((folder / "messages.json").read_text())
                self.assertEqual(
                    messages, sent[-1]["messages"] + [responses[-1]["choices"][0]["message"]]
                )
                returned_tools = {
                    m["tool_call_id"]: json.loads(m["content"])
                    for m in messages
                    if m["role"] == "tool"
                }
                for n in range(1, 3):
                    trace = json.loads((folder / f"tool-{n}.json").read_text())
                    self.assertEqual(trace["api_observation"], returned_tools[trace["call"]["id"]])
                    self.assertGreaterEqual(trace["seconds"], 0)
                self.assertTrue(any(m.get("reasoning_content") == "constructed" for m in messages))
            self.assertEqual(executed, order)
            self.assertTrue(all(r["tool_choice"] == "auto" for r in sent))
            self.assertEqual(sent[0]["messages"][0]["role"], "system")
            self.assertEqual(sent[1]["messages"][-1]["role"], "tool")
            self.assertEqual(len(sent), 2 if batched else 3)
            if batched:
                self.assertEqual([m["role"] for m in sent[1]["messages"][-2:]], ["tool", "tool"])

    def test_malformed_candidates_allow_model_to_recover_and_finish(self):
        from alphaapollo.domains.bio.tools.scientific import BIO_TOOL_SPECS
        from alphaapollo.tool_execution.tools import ToolCatalog

        catalog = ToolCatalog(s for s in BIO_TOOL_SPECS if s.tool_id == "bio_database_retrieve")
        unit = {
            "unit_id": "constructed",
            "cell": "K562",
            "candidates": ["A", "B"],
            "examples": {"H": []},
        }
        responses = [
            {
                "usage": {"total_tokens": 100},
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": str(i),
                                    "type": "function",
                                    "function": {
                                        "name": "bio_database_retrieve",
                                        "arguments": json.dumps({"candidate_ids": ids}),
                                    },
                                }
                                for i, ids in enumerate(([{"gene": "A"}], [["B"]]))
                            ],
                        }
                    }
                ],
            },
            {
                "usage": {"total_tokens": 100},
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": '{"scores":{"A":1,"B":2}}',
                        },
                    }
                ],
            },
        ]
        sent = []

        def api(request, **kwargs):
            sent.append(json.loads(request.data))
            return BytesIO(json.dumps(responses[len(sent) - 1]).encode())

        with (
            tempfile.TemporaryDirectory() as temp,
            patch(
                "run_experiment.make_executor",
                return_value=(
                    SimpleNamespace(catalog=catalog),
                    None,
                    "train-manifest",
                    {"bio_database_retrieve"},
                ),
            ),
            patch("run_experiment.urlopen", side_effect=api),
        ):
            entry = run_episode(
                self.recipe,
                {"api_base": "https://constructed.test/v1", "db_config": None},
                unit,
                "H",
                "agent_only",
                Path(temp),
                threading.Lock(),
                threading.Semaphore(1),
                "constructed-not-a-credential",
            )
            folder = Path(temp) / "episodes" / entry["directory"]
            receipt = json.loads((folder / "receipt.json").read_text())
            self.assertEqual(receipt["status"], "completed")
            self.assertEqual(receipt["total_tokens"], 200)
            self.assertEqual([t["exit_code"] for t in receipt["tool_attempts"]], [2, 2])
            self.assertEqual(json.loads((folder / "scores.json").read_text()), {"A": 1, "B": 2})
            for i, message in enumerate(sent[1]["messages"][-2:], 1):
                self.assertEqual(message["role"], "tool")
                self.assertIn("error", json.loads(message["content"]))
                trace = json.loads((folder / f"tool-{i}.json").read_text())
                self.assertEqual(trace["state"], "completed")
                self.assertEqual(trace["api_observation"], json.loads(message["content"]))

    def test_failed_api_preserves_requests_reasoning_and_rejected_tool(self):
        from alphaapollo.domains.bio.tools.scientific import BIO_TOOL_SPECS
        from alphaapollo.tool_execution.tools import ToolCatalog

        catalog = ToolCatalog(s for s in BIO_TOOL_SPECS if s.tool_id == "artifact_get")
        executor = SimpleNamespace(catalog=catalog)
        unit = {
            "unit_id": "constructed",
            "cell": "K562",
            "candidates": ["A", "B"],
            "examples": {"H": []},
        }
        first = {
            "usage": {"total_tokens": 100},
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "reasoning_content": "returned reasoning",
                        "tool_calls": [
                            {
                                "id": "bad-call",
                                "type": "function",
                                "function": {"name": "artifact_get", "arguments": "{"},
                            }
                        ],
                    }
                }
            ],
        }
        sent = []

        def api(request, **kwargs):
            sent.append(json.loads(request.data))
            if len(sent) == 1:
                return BytesIO(json.dumps(first).encode())
            raise TimeoutError("constructed API timeout")

        with (
            tempfile.TemporaryDirectory() as temp,
            patch(
                "run_experiment.make_executor",
                return_value=(executor, None, "train-manifest", {"artifact_get"}),
            ),
            patch("run_experiment.urlopen", side_effect=api),
        ):
            with self.assertRaises(TimeoutError):
                run_episode(
                    self.recipe,
                    {"api_base": "https://api.provider.test/v1", "db_config": None},
                    unit,
                    "H",
                    "agent_only",
                    Path(temp),
                    threading.Lock(),
                    threading.Semaphore(1),
                    "constructed-not-a-credential",
                )
            (folder,) = (Path(temp) / "episodes").iterdir()
            receipt = json.loads((folder / "receipt.json").read_text())
            self.assertEqual(receipt["status"], "failed")
            self.assertEqual(receipt["counted_tool_attempts"], 1)
            self.assertEqual(receipt["total_tokens"], 100)
            for turn, request in enumerate(sent):
                self.assertEqual(json.loads((folder / f"request-{turn}.json").read_text()), request)
                self.assertNotIn(
                    "constructed-not-a-credential", (folder / f"request-{turn}.json").read_text()
                )
            self.assertEqual(json.loads((folder / "api-0.json").read_text()), first)
            self.assertEqual(json.loads((folder / "api-0.raw").read_bytes()), first)
            self.assertFalse((folder / "api-1.json").exists())
            messages = json.loads((folder / "messages.json").read_text())
            self.assertEqual(messages[-2]["reasoning_content"], "returned reasoning")
            self.assertEqual(
                json.loads(messages[-1]["content"]), {"error": "invalid_json_arguments"}
            )
            self.assertEqual(
                json.loads((folder / "tool-1.json").read_text())["api_observation"],
                json.loads(messages[-1]["content"]),
            )
            self.assertEqual(
                json.loads((folder / "inflight.json").read_text())["state"],
                "unknown_until_response",
            )

    def test_invalid_provider_json_preserves_raw_response(self):
        from alphaapollo.tool_execution.tools import ToolCatalog

        unit = {
            "unit_id": "constructed",
            "cell": "K562",
            "candidates": ["A", "B"],
            "examples": {"H": []},
        }
        executor = SimpleNamespace(catalog=ToolCatalog(()))
        with (
            tempfile.TemporaryDirectory() as temp,
            patch(
                "run_experiment.make_executor",
                return_value=(executor, None, "train-manifest", set()),
            ),
            patch("run_experiment.urlopen", return_value=BytesIO(b"malformed provider JSON")),
        ):
            with self.assertRaises(ValueError):
                run_episode(
                    self.recipe,
                    {"api_base": "https://api.provider.test/v1", "db_config": None},
                    unit,
                    "H",
                    "agent_only",
                    Path(temp),
                    threading.Lock(),
                    threading.Semaphore(1),
                    "constructed-not-a-credential",
                )
            (folder,) = (Path(temp) / "episodes").iterdir()
            self.assertEqual((folder / "api-0.raw").read_bytes(), b"malformed provider JSON")
            self.assertTrue((folder / "request-0.json").exists())
            self.assertFalse((folder / "api-0.json").exists())
            self.assertEqual(json.loads((folder / "receipt.json").read_text())["status"], "failed")

    def test_missing_candidate_blocks_every_test_invocation(self):
        import sys

        from alphadiana.scorer.bio import CandidateKey
        from experiment_config import digest, save, sha
        from grade_experiment import main as grade_main

        hallmarks = [f"H{i}" for i in range(50)]
        unit = {
            "cell": "K562",
            "unit_id": "constructed",
            "rows": {h: [] for h in hallmarks},
            "candidates": ["A", "B"],
            "task": SimpleNamespace(
                package=SimpleNamespace(
                    evaluation_index=tuple(
                        CandidateKey(g, h) for h in hallmarks for g in ["A", "B"]
                    )
                )
            ),
        }
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "run"
            root.mkdir()
            current = {"evaluator_ledger_root": str(Path(temp) / "ledger")}
            admitted_unit(unit)
            snapshot = root / unit["readout_precheck"]["path"]
            snapshot.parent.mkdir()
            snapshot.write_bytes(unit["precheck_decision_bytes"])
            original = {
                **current,
                "units": [
                    {"unit_id": unit["unit_id"], "readout_precheck": unit["readout_precheck"]}
                ],
                "runner_sha256": sha(ROOT / "run_experiment.py"),
                "agent_interface_sha256": digest(
                    {m: agent_interface(self.recipe, m) for m in self.recipe.methods}
                ),
                "implementation_sha256": {
                    n: sha(ROOT / n) for n in ["experiment_config.py", "experiment_assets.py"]
                },
            }
            save(root / "preflight.json", original)
            entries = []
            for h in hallmarks:
                for method in self.recipe.methods:
                    episode = ["constructed", h, method, 42]
                    folder = root / "episodes" / digest(episode)
                    folder.mkdir(parents=True)
                    scores = {"A": 1, "B": 2}
                    if h == hallmarks[-1] and method == "agent_state":
                        scores.pop("B")
                    save(folder / "scores.json", scores)
                    ledger = (
                        {
                            "calls": [
                                {
                                    "status": "completed",
                                    "candidate_ids": ["A", "B"],
                                    "cells_per_candidate": 64,
                                    "candidate_cells": 128,
                                }
                            ]
                        }
                        if method == "agent_state"
                        else None
                    )
                    receipt = {
                        "status": "completed",
                        "episode": episode,
                        "total_tokens": 0,
                        "requests": [],
                        "tool_attempts": [],
                        "scores_sha256": sha(folder / "scores.json"),
                        "state_ledger": ledger,
                    }
                    save(folder / "receipt.json", receipt)
                    entries.append(
                        {
                            "episode": episode,
                            "directory": folder.name,
                            "receipt_sha256": sha(folder / "receipt.json"),
                        }
                    )
            save_lock(
                root / "predictions.lock.json",
                {
                    "schema_version": 2,
                    "status": "complete",
                    "episodes": entries,
                    "preflight_sha256": sha(root / "preflight.json"),
                    "readout_prechecks": {unit["unit_id"]: unit["readout_precheck"]},
                },
            )
            argv = [
                "grade",
                "--config",
                str(ROOT / "k562.yaml"),
                "--runtime",
                "constructed-runtime",
                "--run",
                str(root),
                "--out",
                str(Path(temp) / "grade"),
            ]
            with (
                patch.object(sys, "argv", argv),
                patch(
                    "grade_experiment.load_assets",
                    return_value=({}, [unit], None, current),
                ),
                patch(
                    "alphadiana.data_preprocess.bio.perturbhd.evaluator.build_final_evaluator"
                ) as evaluator,
            ):
                with self.assertRaisesRegex(ValueError, "cover all candidates"):
                    grade_main()
                evaluator.assert_not_called()
                # A receipt from the historical eight-cell sampler cannot be
                # relabeled with a new decision, even if it is under the cap.
                entry = entries[1]
                folder = root / "episodes" / entry["directory"]
                receipt = json.loads((folder / "receipt.json").read_text())
                receipt["state_ledger"]["calls"][0].update(
                    cells_per_candidate=8,
                    candidate_cells=16,
                )
                save(folder / "receipt.json", receipt)
                entry["receipt_sha256"] = sha(folder / "receipt.json")
                entry["receipt_content"] = receipt
                lock = json.loads((root / "predictions.lock.json").read_text())
                lock["episodes"] = entries
                save_lock(root / "predictions.lock.json", lock)
                argv[-1] = str(Path(temp) / "grade-wrong-sampling")
                with self.assertRaisesRegex(ValueError, "sampling differs"):
                    grade_main()
                evaluator.assert_not_called()

    def test_changed_agent_interface_blocks_grading(self):
        import sys

        from experiment_config import save, sha
        from grade_experiment import main as grade_main

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            save(root / "preflight.json", {"agent_interface_sha256": "different-policy"})
            save_lock(
                root / "predictions.lock.json",
                {
                    "schema_version": 2,
                    "status": "complete",
                    "episodes": [None] * self.recipe.episodes,
                    "preflight_sha256": sha(root / "preflight.json"),
                },
            )
            argv = [
                "grade",
                "--config",
                str(ROOT / "k562.yaml"),
                "--runtime",
                "constructed",
                "--run",
                str(root),
                "--out",
                str(root / "grade"),
            ]
            with (
                patch.object(sys, "argv", argv),
                patch("grade_experiment.load_assets", return_value=({}, [], None, {})),
                patch(
                    "alphadiana.data_preprocess.bio.perturbhd.evaluator.build_final_evaluator"
                ) as evaluator,
            ):
                with self.assertRaisesRegex(
                    ValueError, "system prompt or model-visible tool schemas changed"
                ):
                    grade_main()
                evaluator.assert_not_called()

    def test_resident_preflight_starts_attested_worker_and_closes_without_llm(self):
        import sys

        from run_experiment import main as run_main

        binding = SimpleNamespace(
            image_reference="localhost/state@sha256:" + "a" * 64,
            checkpoint_sha256="b" * 64,
            model_spec_digest="c" * 64,
        )
        units = [
            admitted_unit(
                {"unit_id": "k562-seed1", "gpu": "5", "model": SimpleNamespace(binding=binding)}
            )
        ]
        worker = SimpleNamespace(manifest={"mode": "resident"})
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "preflight"
            argv = [
                "runner",
                "--config",
                str(ROOT / "k562.yaml"),
                "--runtime",
                "constructed",
                "--out",
                str(output),
                "--preflight",
            ]
            with (
                patch.object(sys, "argv", argv),
                patch(
                    "run_experiment.load_assets",
                    return_value=({"state_execution": {"mode": "resident"}}, units, None, {}),
                ),
                patch(
                    "alphaapollo.domains.bio.tools.state_runtime.ResidentStateRuntime"
                ) as factory,
                patch("run_experiment.urlopen") as api,
            ):
                factory.return_value.__enter__.return_value = worker
                run_main()
                factory.return_value.__enter__.assert_called_once()
                factory.return_value.__exit__.assert_called_once()
                api.assert_not_called()
            receipt = json.loads((output / "preflight.json").read_text())
            self.assertIn("state_runtime_sha256", receipt)
            self.assertEqual(
                json.loads((output / "state-runtime.json").read_text())["workers"],
                {"k562-seed1": {"gpu": "5", "manifest": worker.manifest}},
            )

    def test_resident_startup_failure_blocks_api_and_preflight_success(self):
        import sys

        from run_experiment import main as run_main

        binding = SimpleNamespace(
            image_reference="localhost/state@sha256:" + "a" * 64,
            checkpoint_sha256="b" * 64,
            model_spec_digest="c" * 64,
        )
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "run"
            argv = [
                "runner",
                "--config",
                str(ROOT / "k562.yaml"),
                "--runtime",
                "constructed",
                "--out",
                str(output),
            ]
            with (
                patch.object(sys, "argv", argv),
                patch(
                    "run_experiment.load_assets",
                    return_value=(
                        {"state_execution": {"mode": "resident"}},
                        [
                            admitted_unit(
                                {
                                    "unit_id": "k562-seed1",
                                    "gpu": "5",
                                    "model": SimpleNamespace(binding=binding),
                                }
                            )
                        ],
                        None,
                        {},
                    ),
                ),
                patch(
                    "alphaapollo.domains.bio.tools.state_runtime.ResidentStateRuntime"
                ) as factory,
                patch("run_experiment.urlopen") as api,
            ):
                factory.return_value.__enter__.side_effect = RuntimeError("worker unavailable")
                with self.assertRaisesRegex(RuntimeError, "worker unavailable"):
                    run_main()
                api.assert_not_called()
                self.assertEqual(
                    json.loads((output / "preflight.json").read_text())["status"], "admitted"
                )
                self.assertTrue((output / "execution-failure.json").exists())

    def test_four_resident_models_share_two_gpus_and_cleanup_after_partial_startup(self):
        import sys

        from run_experiment import main as run_main

        units, workers = [], []
        for cell, gpu, token in zip(
            ("k562", "rpe1", "hepg2", "jurkat"), ("5", "5", "7", "7"), "abcd", strict=True
        ):
            binding = SimpleNamespace(
                image_reference="localhost/" + cell + "@sha256:" + token * 64,
                checkpoint_sha256=token * 64,
                model_spec_digest=token * 64,
            )
            units.append(
                admitted_unit(
                    {
                        "unit_id": cell + "-seed1",
                        "gpu": gpu,
                        "model": SimpleNamespace(binding=binding),
                    }
                )
            )
            workers.append(SimpleNamespace(manifest={"mode": "resident", "model": cell}))
        for fail_at in (None, 2):
            with self.subTest(fail_at=fail_at), tempfile.TemporaryDirectory() as temp:
                output = Path(temp) / "preflight"
                contexts = [MagicMock() for _ in units]
                for context, worker in zip(contexts, workers, strict=True):
                    context.__enter__.return_value = worker
                if fail_at is not None:
                    contexts[fail_at].__enter__.side_effect = RuntimeError(
                        "memory admission failed"
                    )
                argv = [
                    "runner",
                    "--config",
                    str(ROOT / "four_cells.yaml"),
                    "--runtime",
                    "constructed",
                    "--out",
                    str(output),
                    "--preflight",
                ]
                with (
                    patch.object(sys, "argv", argv),
                    patch(
                        "run_experiment.load_assets",
                        return_value=({"state_execution": {"mode": "resident"}}, units, None, {}),
                    ),
                    patch(
                        "alphaapollo.domains.bio.tools.state_runtime.ResidentStateRuntime",
                        side_effect=contexts,
                    ) as factory,
                    patch("run_experiment.urlopen") as api,
                ):
                    if fail_at is None:
                        run_main()
                        record = json.loads((output / "state-runtime.json").read_text())
                        self.assertEqual(record["schema_version"], 2)
                        self.assertEqual(
                            record["workers"],
                            {
                                unit["unit_id"]: {"gpu": unit["gpu"], "manifest": worker.manifest}
                                for unit, worker in zip(units, workers, strict=True)
                            },
                        )
                    else:
                        with self.assertRaisesRegex(RuntimeError, "memory admission failed"):
                            run_main()
                        self.assertEqual(
                            json.loads((output / "preflight.json").read_text())["status"],
                            "admitted",
                        )
                    started = len(units) if fail_at is None else fail_at
                    for context in contexts[:started]:
                        context.__exit__.assert_called_once()
                    for call, unit in zip(factory.call_args_list, units, strict=False):
                        self.assertEqual(call.kwargs["profile"].gpus, (unit["gpu"],))
                        self.assertEqual(
                            call.kwargs["checkpoint_sha256"],
                            unit["model"].binding.checkpoint_sha256,
                        )
                    api.assert_not_called()

    def test_episode_routes_to_its_model_when_resident_workers_share_a_gpu(self):
        workers = {"k562-seed1": object(), "rpe1-seed1": object()}
        for ident, worker in workers.items():
            with self.subTest(unit=ident), tempfile.TemporaryDirectory() as temp:
                unit = {"unit_id": ident, "gpu": "5", "candidates": ["GENE"]}
                with patch(
                    "run_experiment.make_executor", side_effect=RuntimeError("routing probe")
                ) as executor:
                    with self.assertRaisesRegex(RuntimeError, "routing probe"):
                        run_episode(
                            self.recipe,
                            {"db_config": None, "state_runtimes": workers},
                            unit,
                            "HALLMARK",
                            "agent_state",
                            Path(temp),
                            threading.Lock(),
                            threading.Semaphore(4),
                            "constructed-key",
                        )
                    self.assertIs(executor.call_args.args[-1], worker)


if __name__ == "__main__":
    unittest.main()
