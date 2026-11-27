"""Allocation contracts and end-to-end replay with explicitly synthetic cells."""

import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from alphaapollo.prompts import prompt_resource
from examples.bio.minicell.allocation.bank import Bank
from examples.bio.minicell.allocation.config import Config, read, save, task_matrix
from examples.bio.minicell.allocation.experiment import (
    AwaitingResponse,
    QueuePlanner,
    run_episode,
    top_five,
)
from examples.bio.minicell.assets import frozen, sha


@pytest.fixture
def bundle(tmp_path):
    root = tmp_path / "bank"
    root.mkdir()
    ids, phenos = frozen()["candidate_ids"], frozen()["phenotype_ids"]
    genes = [f"G{i}" for i in range(1694)]
    axes = {
        "test_ids": ids,
        "phenotype_ids": phenos,
        "gene_ids": genes,
        "train_ids": [f"TRAIN{i}" for i in range(60)],
    }
    save(root / "axes.json", axes)
    values = np.zeros((3, 100, 11, 1694))
    values[:, :, 0, 0] = np.arange(100)
    values[:, :, 1:, 0] = -np.arange(100)[None, :, None]
    np.save(root / "blocks.npy", values)
    weights = np.zeros((50, 1694))
    weights[:, 0] = 1
    np.savez(
        root / "head.npz",
        x_mean=np.zeros(1694),
        x_scale=np.ones(1694),
        coefficients=weights,
        intercept=np.zeros(50),
    )
    entries = [
        {"group": r, "candidate": c, "ordinal": o, "sha256": "1" * 64, "seed": o, "path": "fixture"}
        for r in range(3)
        for c in ids
        for o in range(11)
    ]
    save(root / "blocks.json", entries)
    save(
        root / "train-prompts.json",
        {p: "Synthetic public TRAIN context; not real benchmark data." for p in phenos},
    )
    save(
        root / "manifest.json",
        {
            "kind": "independent_paired_blocks",
            "synthetic": True,
            "source_identity": {"checkpoint_sha256": "0" * 64},
            "basal_sha256": "0" * 64,
            "files": {
                name: sha(root / name)
                for name in [
                    "axes.json",
                    "head.npz",
                    "blocks.npy",
                    "blocks.json",
                    "train-prompts.json",
                ]
            },
        },
    )
    bank = Bank(root, sha(root / "manifest.json"))
    cfg = Config(
        bank_manifest_sha256=sha(root / "manifest.json"),
        prompt_sha256=hashlib.sha256(
            prompt_resource("domains.bio.minicell.allocation", suffix=".txt").read_bytes()
        ).hexdigest(),
        pilot_phenotypes=phenos[:5],
        pilot_selection_sha256="0" * 64,
        planner={
            "model": "gpt-5.6-sol",
            "provider_identity": "synthetic-fixture",
            "max_total_tokens": 1000000,
            "max_request_tokens": 50000,
        },
    )

    # Real H5AD serialization is exercised; only cell generation is synthetic.
    def matrix(group, purchases):
        ad = pytest.importorskip("anndata", reason="H5AD replay needs the optional bio extra")

        labels = [c for c, _ in purchases for _ in range(8)] + ["non-targeting"] * 64
        return ad.AnnData(
            np.ones((len(labels), 1694), dtype=np.float32),
            obs=pd.DataFrame(
                {"gene": labels, "cell_line": "k562"},
                index=[f"cell{i}" for i in range(len(labels))],
            ),
            var=pd.DataFrame(index=genes),
        )

    bank.matrix = matrix
    return bank, cfg


def test_matrix_and_strict_config(bundle):
    _, cfg = bundle
    assert [len(task_matrix(cfg, s)) for s in ["pilot", "main", "ablation"]] == [60, 600, 300]
    for change in [
        {"allocation_rounds": 5},
        {"unknown": True},
        {"repeat_to_rng_group": [0, 0, 2]},
        {"initial_llm_prior": "astra"},
    ]:
        with pytest.raises(ValueError):
            Config.model_validate({**cfg.model_dump(), **change})
    with pytest.raises(ValueError, match="analysis grant"):
        cfg.require_arm("T")


def test_fixed_greedy_and_seal_resume(bundle, tmp_path):
    bank, cfg = bundle
    f = run_episode(cfg, bank, tmp_path / "F", phenotype=bank.phenotypes[0], repeat=0, arm="F")
    g = run_episode(cfg, bank, tmp_path / "G", phenotype=bank.phenotypes[0], repeat=0, arm="G")
    assert f["logical_candidate_cells"] == g["logical_candidate_cells"] == 1200
    assert f["logical_state_calls"] == 11
    assert max(r["target_cells"] for r in f["scores"]) == 88
    assert f["scores"] != g["scores"]
    assert (
        run_episode(cfg, bank, tmp_path / "F", phenotype=bank.phenotypes[0], repeat=0, arm="F") == f
    )
    save(tmp_path / "F/predictions.json", {})
    with pytest.raises(ValueError, match="sealed episode changed"):
        run_episode(cfg, bank, tmp_path / "F", phenotype=bank.phenotypes[0], repeat=0, arm="F")


class FixturePlanner:
    def __init__(self, cfg):
        self.cfg, self.calls = cfg, 0

    def __call__(self, key, body):
        self.calls += 1
        messages = body["input"]
        if len(messages) == 1:
            # Deliberately choose the canonical first five, not top-five, to test policy ownership.
            call = {
                "name": "record_experiment_plan",
                "arguments": {
                    "hypothesis": "Synthetic policy",
                    "candidate_ids": frozen()["candidate_ids"][:5],
                    "predicted_observation": "A signed effect",
                    "falsification_condition": "Opposite signed effect",
                },
            }
        elif len(messages) == 3:
            call = {
                "name": "state_predict",
                "arguments": {"candidate_ids": frozen()["candidate_ids"][:5]},
            }
        else:
            result = json.loads(messages[-1]["content"].split("Tool result: ", 1)[1])["result"]
            c = next(iter(result["effects"]))
            call = {
                "name": "record_experiment_interpretation",
                "arguments": {
                    "interpretation": "Observed the exact returned value",
                    "claims": [
                        {
                            "candidate_id": c,
                            "response_artifact_id": result["response_manifest_artifact_id"],
                            "value": result["effects"][c],
                        }
                    ],
                },
            }
        return {
            "status": "completed",
            "model": self.cfg.planner.model,
            "provider_identity": self.cfg.planner.provider_identity,
            "usage": {"total_tokens": 10},
            "calls": [call],
            "text": "",
        }


@pytest.mark.parametrize("effort", ["medium", "high"])
def test_agent_end_to_end_and_provider_resume(bundle, tmp_path, effort):
    bank, cfg = bundle
    cfg = Config.model_validate(
        {**cfg.model_dump(), "planner": {**cfg.planner.model_dump(), "reasoning_effort": effort}}
    )
    agent = FixturePlanner(cfg)
    destination = tmp_path / "A"
    kwargs = dict(phenotype=bank.phenotypes[0], repeat=0, arm="A")
    queue = QueuePlanner(tmp_path / "queue")
    with pytest.raises(AwaitingResponse):
        run_episode(cfg, bank, destination, planner=queue, **kwargs)
    request = next((tmp_path / "queue").glob("*/request.json"))
    assert read(request)["reasoning"] == {"effort": effort}
    result = run_episode(cfg, bank, destination, planner=agent, **kwargs)
    assert agent.calls == 30
    assert result["final_ranking_owner"] == "coordinator_frozen_mapper"
    assert result["synthetic"] is True
    journal = read(destination / "journal.json")
    assert len(journal["rounds"]) == 10 and all(r["tool_attempts"] == 3 for r in journal["rounds"])
    assert all(r["target_cells"] == 88 for r in result["scores"][:5])
    run_episode(cfg, bank, destination, planner=agent, **kwargs)
    assert agent.calls == 30


def test_bank_corruption_and_tie_order(bundle):
    bank, cfg = bundle
    rows = [{"candidate_id": c, "effect": 0} for c in bank.ids]
    assert top_five(rows) == bank.ids[:5]
    save(bank.root / "axes.json", {})
    with pytest.raises(ValueError, match="bank input changed"):
        Bank(bank.root, cfg.bank_manifest_sha256)


def test_unknown_provider_reservation_is_not_retried(bundle, tmp_path):
    from examples.bio.minicell.allocation.transport import serve_one, usage

    _, cfg = bundle
    root = tmp_path / "queue"
    save(
        root / "job/request.json",
        {
            "model": cfg.planner.model,
            "reasoning": {"effort": "medium"},
            "tool_choice": "required",
            "parallel_tool_calls": False,
        },
    )
    calls = []

    def failed(*_):
        calls.append(1)
        raise TimeoutError("connection lost")

    with pytest.raises(TimeoutError):
        serve_one(root, cfg, failed)
    with pytest.raises(ValueError, match="unsettled provider"):
        serve_one(root, cfg, failed)
    assert calls == [1]
    assert usage(root, cfg)["unknown_reserved_tokens"] == cfg.planner.max_request_tokens


def test_signed_ranking_and_ungranted_artifact(bundle, tmp_path):
    from alphaapollo.tool_execution import ArtifactStore
    from examples.bio.adaptive_vc import AdaptiveVCBudget, AdaptiveVCBudgetLedger
    from examples.bio.minicell.allocation.experiment import accepted, invoke, public_grants
    from examples.bio.minicell.allocation.tools import ReplayPredictor, executor

    bank, cfg = bundle
    ledger = AdaptiveVCBudgetLedger(
        tmp_path / "ledger.json",
        budget=AdaptiveVCBudget(1200, 11, 88, tuple(range(11))),
        candidates=bank.ids,
        cells_per_candidate=8,
    )
    ledger.initialize()
    predictor = ReplayPredictor(
        bank, 0, bank.phenotypes[0], ledger, ArtifactStore(tmp_path / "artifacts")
    )
    ex = executor(cfg, "A", predictor)
    scout = accepted(
        invoke(ex, tmp_path, "state_predict", {"candidate_ids": bank.ids}, "scout", "test")
    )
    for i in range(2):
        accepted(
            invoke(
                ex,
                tmp_path,
                "state_predict",
                {"candidate_ids": bank.ids[-5:]},
                f"append{i}",
                "test",
            )
        )
    response = accepted(
        invoke(
            ex, tmp_path, "state_predict", {"candidate_ids": bank.ids[-5:]}, "append-final", "test"
        )
    )
    analyzed = accepted(
        invoke(
            ex,
            tmp_path,
            "response_analyze",
            {"response_artifact_id": response["response_manifest_artifact_id"]},
            "analyze",
            "test",
        )
    )
    # The canonical analysis artifact is in the tool response's artifact envelope.
    analysis_response = read(tmp_path / "tools/analyze/response.json")
    artifact = json.loads(analysis_response["stdout"])["artifact"]["id"]
    ranked = accepted(
        invoke(
            ex, tmp_path, "effect_to_hit_rank", {"analysis_artifact_id": artifact}, "rank", "test"
        )
    )
    assert analyzed["score_direction"] == ranked["score_direction"] == "higher_is_better"
    assert ranked["ranking"][0] == bank.ids[-6]
    assert (
        invoke(
            ex, tmp_path, "artifact_get", {"artifact_id": "unbought-future-block"}, "denied", "test"
        ).exit_code
        != 0
    )
    assert scout["candidate_count"] == 100 and public_grants(tmp_path)


def test_pilot_cannot_open_test_grading(bundle, tmp_path):
    from examples.bio.minicell.allocation.report import grade

    _, cfg = bundle
    save(tmp_path / "pilot.json", {"config_sha256": cfg.identity(), "stage": "pilot"})
    save(tmp_path / "pilot.seal.json", {"collection_sha256": sha(tmp_path / "pilot.json")})
    with pytest.raises(ValueError, match="pilot never"):
        grade(
            cfg,
            tmp_path / "pilot.json",
            tmp_path / "missing-evaluator",
            tmp_path / "missing-truth",
            tmp_path / "out",
        )
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("effort", ["medium", "high"])
def test_transport_admission_and_saved_success(bundle, tmp_path, effort):
    from examples.bio.minicell.allocation.transport import serve_one, usage

    _, cfg = bundle
    original_identity = cfg.identity()
    cfg = Config.model_validate(
        {**cfg.model_dump(), "planner": {**cfg.planner.model_dump(), "reasoning_effort": effort}}
    )
    assert (cfg.identity() == original_identity) == (effort == "medium")
    with pytest.raises(ValueError):
        Config.model_validate(
            {
                **cfg.model_dump(),
                "planner": {**cfg.planner.model_dump(), "reasoning_effort": "typo"},
            }
        )
    root = tmp_path / "queue"
    body = {
        "model": cfg.planner.model,
        "reasoning": {"effort": effort},
        "tool_choice": "required",
        "parallel_tool_calls": False,
    }
    save(root / "first/request.json", body)
    reply = {
        "status": "completed",
        "model": cfg.planner.model,
        "provider_identity": cfg.planner.provider_identity,
        "usage": {"total_tokens": 970000},
        "text": "",
        "calls": [{"name": "state_predict", "arguments": {}}],
    }
    calls = []

    def send(actual_body, _timeout):
        assert actual_body["reasoning"] == {"effort": effort}
        calls.append(1)
        return reply

    assert serve_one(root, cfg, send) == "first"
    assert serve_one(root, cfg, send) is None
    save(root / "second/request.json", body)
    with pytest.raises(ValueError, match="admission limit"):
        serve_one(root, cfg, send)
    assert len(calls) == 1 and usage(root, cfg)["known_tokens"] == 970000
    save(
        root / "budget-authorization.json",
        {
            "config_sha256": cfg.identity(),
            "original_limit": 1000000,
            "approved_total_limit": 2000000,
            "authorization": "test fixture approval; not a live grant",
        },
    )
    assert serve_one(root, cfg, send) == "second"
    assert len(calls) == 2 and usage(root, cfg)["limit"] == 2000000
    assert read(root / "first/response.json") == reply


def test_provider_stream_preserves_public_calls_only(bundle):
    from examples.bio.minicell.allocation.transport import parse_stream

    _, cfg = bundle
    events = [
        {"type": "response.reasoning.delta", "delta": "private contents must not be returned"},
        {
            "type": "response.output_item.added",
            "item": {"id": "c", "type": "function_call", "name": "state_predict", "arguments": ""},
        },
        {
            "type": "response.function_call_arguments.done",
            "item_id": "c",
            "arguments": '{"candidate_ids":["A"]}',
        },
        {
            "type": "response.completed",
            "response": {
                "model": cfg.planner.model,
                "status": "completed",
                "usage": {"total_tokens": 7},
                "output": [],
            },
        },
    ]
    result = parse_stream(
        [b"data: " + json.dumps(e).encode() for e in events],
        model=cfg.planner.model,
        provider_identity=cfg.planner.provider_identity,
        timeout_s=10,
    )
    assert result["calls"] == [{"name": "state_predict", "arguments": {"candidate_ids": ["A"]}}]
    assert "private contents" not in json.dumps(result)


def test_bounded_batch_and_collection_integrity(bundle, tmp_path):
    from examples.bio.minicell.allocation.batch import run_batch
    from examples.bio.minicell.allocation.report import collect, read_collection

    bank, cfg = bundle
    tasks = [{"phenotype": bank.phenotypes[0], "repeat": 0, "arm": a} for a in ["F", "G"]]
    root = tmp_path / "runs"
    result = run_batch(cfg, bank, root, tasks, tmp_path / "queue", 1)
    assert result["status"] == "task_limit" and result["completed"] == 1
    result = run_batch(cfg, bank, root, tasks, tmp_path / "queue", 1)
    assert result["status"] == "complete" and result["newly_completed"] == 1
    path = tmp_path / "collected.json"
    report = collect(cfg, root, "pilot", path)
    assert report["completed"] == 2 and report["expected"] == 60
    assert read_collection(path) == report
    save(path, {**report, "completed": 60})
    with pytest.raises(ValueError, match="collection changed"):
        read_collection(path)


@pytest.mark.parametrize("layout", ["flat", "canonical", "independent", "legacy_schedule"])
def test_agent_collection_uses_scheduled_queue_and_audits_original_streams(
    bundle, tmp_path, layout
):
    from examples.bio.minicell.allocation.audit import audit_collection, audit_provider_queue
    from examples.bio.minicell.allocation.batch import run_batch
    from examples.bio.minicell.allocation.report import collect

    bank, cfg = bundle
    task = {"phenotype": cfg.pilot_phenotypes[0], "repeat": 0, "arm": "A"}
    canonical = layout in {"canonical", "legacy_schedule"}
    runs = tmp_path / ("study/pilot/runs" if canonical else "study/runs")
    queue = tmp_path / (
        "independent-transport"
        if layout == "independent"
        else "study/pilot/queue"
        if canonical
        else "study/queue"
    )
    assert run_batch(cfg, bank, runs, [task], queue, 1)["status"] == "awaiting_provider"
    if layout == "legacy_schedule":
        old_schedule = read(runs / "schedule.json")
        old_schedule.pop("provider_queue")
        save(runs / "schedule.json", old_schedule)
    fixture = FixturePlanner(cfg)
    queued = QueuePlanner(queue)
    save(queue / "identity.json", {"config_sha256": cfg.identity()})

    def captured_reply(key, body):
        with pytest.raises(AwaitingResponse):
            queued(key, body)
        reply = fixture(key, body)
        save(queue / key / "started.json", {"reserved_tokens": cfg.planner.max_request_tokens})
        save(queue / key / "response.json", reply)
        event = {
            "type": "response.completed",
            "response": {
                "model": reply["model"],
                "status": reply["status"],
                "usage": reply["usage"],
                "output": [
                    {
                        "type": "function_call",
                        "name": c["name"],
                        "arguments": json.dumps(c["arguments"]),
                    }
                    for c in reply["calls"]
                ],
            },
        }
        stream = queue / "provider-streams" / (key + ".sse")
        stream.parent.mkdir(exist_ok=True)
        stream.write_bytes(b"data: " + json.dumps(event).encode() + b"\n\n")
        save(
            stream.with_suffix(".json"),
            {
                "stream_sha256": sha(stream),
                "request_sha256": hashlib.sha256(
                    json.dumps(body, sort_keys=True).encode()
                ).hexdigest(),
            },
        )
        return reply

    run_episode(cfg, bank, runs / "A/0" / task["phenotype"], planner=captured_reply, **task)
    assert fixture.calls == 30
    assert len(audit_provider_queue(cfg, queue)["receipts"]) == 30
    assert run_batch(cfg, bank, runs, [task], queue, 1)["status"] == "complete"
    output = tmp_path / "collection.json"
    batch = collect(cfg, runs, "pilot", output)
    assert batch["completed"] == 1
    assert read(runs / "schedule.json")["provider_queue"] == str(queue.resolve())
    assert batch["provider_queues"] == {"pilot": str(queue.resolve())}
    audited = audit_collection(cfg, output)
    assert audited["verified_episodes"] == 1
    assert len(audited["provider_transcripts"]["pilot"]["receipts"]) == 30
    wrong_queue = tmp_path / "wrong-queue"
    with pytest.raises(ValueError, match="scheduled provider queue changed"):
        run_batch(cfg, bank, runs, [task], wrong_queue, 1)
    with pytest.raises(ValueError, match="differs from schedule"):
        collect(cfg, runs, "pilot", tmp_path / "conflict.json", queue=wrong_queue)
    assert not wrong_queue.exists()
    assert not (tmp_path / "conflict.json").exists()
    if canonical:
        # Older collections retain their canonical run root, without a queue map.
        legacy = {k: v for k, v in batch.items() if k != "provider_queues"}
        old = tmp_path / "old-collection.json"
        save(old, legacy)
        save(old.with_suffix(".seal.json"), {"collection_sha256": sha(old)})
        assert audit_collection(cfg, old)["verified_episodes"] == 1
    # Direct, unscheduled episodes can bind their actual queue at collection.
    (runs / "schedule.json").unlink()
    direct = collect(cfg, runs, "pilot", tmp_path / "direct.json", queue=queue)
    assert direct["provider_queues"] == batch["provider_queues"]


@pytest.mark.parametrize("inside_queue", ["truth", "evaluator", "output"])
def test_grader_keeps_test_inputs_outside_separate_provider_queue(
    bundle, tmp_path, monkeypatch, inside_queue
):
    from examples.bio.minicell.allocation import report

    _, cfg = bundle
    queue = tmp_path / "separate-transport"
    queue.mkdir()
    paths = {name: tmp_path / name for name in ("truth", "evaluator", "output")}
    paths[inside_queue] = queue / inside_queue
    paths["truth"].write_bytes(b"constructed private data")
    paths["evaluator"].write_text("# constructed evaluator, never executed\n")
    monkeypatch.setattr(
        report,
        "frozen",
        lambda: {
            **frozen(),
            "native_evaluator_sha256": sha(paths["evaluator"]),
            "truth_sha256": sha(paths["truth"]),
        },
    )
    collection = tmp_path / "collection.json"
    save(
        collection,
        {
            "stage": "main",
            "config_sha256": cfg.identity(),
            "completed": 600,
            "expected": 600,
            "run_root": str(tmp_path / "runs"),
            "provider_queues": {"main": str(queue)},
            "records": [
                {**task, "result": {"synthetic": False}} for task in task_matrix(cfg, "main")
            ],
        },
    )
    save(collection.with_suffix(".seal.json"), {"collection_sha256": sha(collection)})
    save(collection.with_suffix(".audit.json"), {})
    monkeypatch.setattr("examples.bio.minicell.allocation.audit.audit_collection", lambda *_: {})
    with pytest.raises(ValueError, match="must stay outside the controller run root"):
        report.grade(cfg, collection, paths["evaluator"], paths["truth"], paths["output"])
    assert not paths["output"].exists()


def test_freeze_selection_and_no_database_network(bundle, tmp_path):
    from alphaapollo.domains.bio.tools.database_retrieval import (
        DatabaseRetrievalConfig,
        DatabaseRetrieveInput,
    )
    from alphaapollo.domains.bio.tools.retrieval_http import RetrievalUnavailable
    from examples.bio.minicell.allocation.preflight import FrozenRetriever, check

    bank, cfg = bundle
    receipt = tmp_path / "pilot.json"
    save(receipt, {"phenotypes": cfg.pilot_phenotypes, "test_labels_read": False})
    cfg = Config.model_validate({**cfg.model_dump(), "pilot_selection_sha256": sha(receipt)})
    assert check(cfg, bank, receipt)["status"] == "inputs_verified"
    save(receipt, {"phenotypes": cfg.pilot_phenotypes, "test_labels_read": True})
    with pytest.raises(ValueError, match="selection changed"):
        check(cfg, bank, receipt)
    db = DatabaseRetrievalConfig(cache_dir=str(tmp_path / "db"), mode="replay", sources={"go": {}})
    retriever = FrozenRetriever(db, ["go"])
    retriever.client.opener = lambda *_args, **_kwargs: pytest.fail("replay attempted network")
    with pytest.raises(RetrievalUnavailable, match="all_requested"):
        retriever.retrieve(DatabaseRetrieveInput(candidate_ids=["TP53"]))
    with pytest.raises(ValueError, match="limit at 5"):
        retriever.retrieve(
            DatabaseRetrieveInput(candidate_ids=["TP53"], max_records_per_candidate=1)
        )


def test_invalid_plan_and_denied_tools_consume_attempts(bundle, tmp_path):
    from alphaapollo.domains.bio.tools.research_protocol import ResearchJournal
    from alphaapollo.tool_execution import ArtifactStore, ExecutionContext, ToolRequest
    from examples.bio.adaptive_vc import AdaptiveVCBudget, AdaptiveVCBudgetLedger
    from examples.bio.minicell.allocation.tools import ReplayPredictor, executor

    bank, cfg = bundle
    ledger = AdaptiveVCBudgetLedger(
        tmp_path / "ledger.json",
        budget=AdaptiveVCBudget(1200, 11, 88, tuple(range(11))),
        candidates=bank.ids,
        cells_per_candidate=8,
    )
    ledger.initialize()
    predictor = ReplayPredictor(
        bank, 0, bank.phenotypes[0], ledger, ArtifactStore(tmp_path / "artifacts")
    )
    journal = ResearchJournal(tmp_path / "journal.json")
    journal.initialize("test")
    binding = journal.open_round("test", max_tool_calls=20)
    ex = executor(cfg, "A", predictor, journal, binding)
    for tool, args in [
        ("record_experiment_plan", {"candidate_ids": bank.ids[:3]}),
        ("record_experiment_plan", {"candidate_ids": [{}] * 5}),
        ("benchmark_validate", {}),
    ]:
        response = ex.execute(
            ToolRequest(tool_id=tool, call_id=str(len(args)) + tool, arguments=args),
            ExecutionContext(session_id="test"),
        )
        assert response.exit_code != 0
    record = journal.public_records()[0]
    assert record["tool_attempts"] == 3 and record["phase"] == "awaiting_plan"
    assert not ledger.snapshot()["calls"]


def test_paired_summary_keeps_hallmarks_paired():
    from examples.bio.minicell.allocation.report import summarize

    rows = []
    for arm, value in [
        ("F", 0.1),
        ("G", 0.2),
        ("A", 0.4),
        ("T", 0.5),
        ("A_analysis", 0.45),
        ("A_database", 0.43),
    ]:
        for repeat in range(3):
            for i in range(50):
                for metric in ["recall_at_budget", "recall_at_fdr"]:
                    rows.append(
                        {
                            "arm": arm,
                            "repeat": repeat,
                            "phenotype": str(i),
                            "metric": metric,
                            "value": value + i / 1000,
                        }
                    )
    summary, pairs = summarize(pd.DataFrame(rows), 0)
    assert len(summary) == 6
    result = next(r for r in pairs if r["contrast"] == "T-A" and r["metric"] == "recall_at_budget")
    assert result["mean"] == pytest.approx(0.1)
    assert result["phenotype_bootstrap_95"] == pytest.approx([0.1, 0.1])
    assert {r["contrast"] for r in pairs} == {
        "G-F",
        "A-G",
        "T-A",
        "A_analysis-A",
        "A_database-A",
        "T-A_analysis",
        "T-A_database",
        "T-A_analysis-A_database+A",
    }
    interaction = next(r for r in pairs if r["contrast"] == "T-A_analysis-A_database+A")
    assert interaction["mean"] == pytest.approx(0.02)


def test_ablation_reuse_requires_identical_complete_main(bundle, tmp_path):
    from examples.bio.minicell.allocation.report import collect

    _, cfg = bundle
    parent = tmp_path / "main.json"
    save(
        parent,
        {"config_sha256": cfg.identity(), "stage": "main", "completed": 599, "expected": 600},
    )
    save(parent.with_suffix(".seal.json"), {"collection_sha256": sha(parent)})
    with pytest.raises(ValueError, match="complete, identical"):
        collect(cfg, tmp_path / "absent", "ablation", tmp_path / "out.json", parent)


def test_full_grader_boundary_with_synthetic_native_abi(bundle, tmp_path, monkeypatch):
    """Exercise the complete matrix/Parquet/native ABI with test-only data, not TEST effects."""
    from examples.bio.minicell.allocation import report

    bank, cfg = bundle
    truth = tmp_path / "synthetic.pq"
    pd.DataFrame(
        [
            {"pert": c, "pheno": p, "mean_diff": float(i), "split-1": "test"}
            for p in bank.phenotypes
            for i, c in enumerate(bank.ids)
        ]
    ).to_parquet(truth)
    evaluator = tmp_path / "abi_fixture.py"
    evaluator.write_text("""import pandas as pd
def insert_rank_hits(values, top_frac, ascending):
    assert top_frac == .02 and ascending is False
    assert len(values) == 5000
    return values.assign(hit=values.effect >= 98)
def evaluate_hit_prioritization(pred, labels, budgets):
    assert budgets == [.05]
    assert len(pred) == len(labels) == 5000
    assert len(pred.merge(labels, on=["pert", "pheno"])) == 5000
    return pd.DataFrame({"pheno":sorted(pred.pheno.unique()),"recall":1.0})
def evaluate_hit_simulation(pred, labels, fdrs, tie_n_mc_samples, seed):
    assert fdrs == [.2] and tie_n_mc_samples == 100 and seed == 0
    return pd.DataFrame({"pheno":sorted(pred.pheno.unique()),"recall":0.5})
""")
    identities = {**frozen(), "native_evaluator_sha256": sha(evaluator), "truth_sha256": sha(truth)}
    monkeypatch.setattr(report, "frozen", lambda: identities)
    records = [
        {
            **t,
            "result": {
                "synthetic": False,
                "scores": [{"candidate_id": c, "effect": float(i)} for i, c in enumerate(bank.ids)],
            },
        }
        for t in task_matrix(cfg, "main")
    ]
    path = tmp_path / "collection.json"
    save(
        path,
        {
            "stage": "main",
            "config_sha256": cfg.identity(),
            "completed": 600,
            "expected": 600,
            "records": records,
            "cost": {},
        },
    )
    save(path.with_suffix(".seal.json"), {"collection_sha256": sha(path)})
    save(path.with_suffix(".audit.json"), {})
    monkeypatch.setattr("examples.bio.minicell.allocation.audit.audit_collection", lambda *_: {})
    result = report.grade(cfg, path, evaluator, truth, tmp_path / "grade")
    assert len(result["summary"]) == 4 and result["complete_tasks"] == 600
    assert all(r["recall_at_budget"] == 1 and r["recall_at_fdr"] == 0.5 for r in result["summary"])
    assert len(pd.read_csv(tmp_path / "grade/per-task.csv")) == 1200


@pytest.mark.parametrize("arm", ["T", "A_analysis", "A_database"])
def test_tool_arms_use_same_budget_and_context(bundle, tmp_path, arm):
    from alphaapollo.domains.bio.tools.database_retrieval import DatabaseRetrievalConfig

    bank, cfg = bundle
    raw = cfg.model_dump()
    db = DatabaseRetrievalConfig(cache_dir=str(tmp_path / "db"), mode="replay", sources={"go": {}})
    db.client()
    raw.update(
        retrieval=db.model_dump(),
        active_database_sources=["go"],
        retrieval_snapshot_sha256=sha(tmp_path / "db/retrieval.sqlite3"),
        analysis={
            "image": "example.invalid/analysis@sha256:" + "1" * 64,
            "candidate_column": "gene",
            "cell_context_column": "cell_line",
            "control_label": "non-targeting",
            "pathway_profile": {
                "revision": "synthetic",
                "gene_sets": {"set": ["G0"]},
                "universe_gene_ids": ["G0", "G1"],
            },
        },
    )
    cfg = Config.model_validate(raw)
    fixture = FixturePlanner(cfg)
    result = run_episode(
        cfg, bank, tmp_path / arm, phenotype=bank.phenotypes[0], repeat=0, arm=arm, planner=fixture
    )
    assert result["logical_candidate_cells"] == 1200 and fixture.calls == 30
    request = read(tmp_path / arm / "rounds/1/exchanges/0/request.json")
    names = {t["name"] for t in request["tools"]}
    assert ("bio_database_retrieve" in names) == (arm != "A_analysis")
    assert ("differential_expression" in names) == (arm != "A_database")
    assert bank.prompts[bank.phenotypes[0]] in request["input"][0]["content"]
