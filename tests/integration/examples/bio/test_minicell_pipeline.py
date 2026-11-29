"""Executable-packet regressions; use BIO_CHECKOUT for the pinned runtime.

All cells and provider replies here are synthetic. No network or GPU is used.
"""

import hashlib
import importlib.util
import io
import json
import subprocess
import sys
from http.client import IncompleteRead
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from alphaapollo.prompts import prompt_resource
from examples.bio.minicell.allocation import audit, pipeline, runtime
from examples.bio.minicell.allocation.yaml_config import bind_environment, load_yaml

PACKET = Path(pipeline.__file__).parent
CHECKOUT = PACKET.parents[3]
spec = importlib.util.spec_from_file_location(
    "allocation_packet_native_tests",
    CHECKOUT / "tests/integration/examples/bio/test_minicell_allocation.py",
)
native = importlib.util.module_from_spec(spec)
spec.loader.exec_module(native)


@pytest.fixture
def environment(monkeypatch, tmp_path):
    bindings = {
        "BIO_CHECKOUT": str(CHECKOUT),
        "BIO_RUN_ROOT": str(tmp_path / "study"),
        "BIO_BANK_SOURCE": str(tmp_path / "source"),
        "BIO_BANK_ASSETS": str(tmp_path / "assets"),
        "BIO_TRAIN_PARQUET": str(tmp_path / "train.pq"),
        "BIO_HALLMARK_GMT": str(tmp_path / "hallmark.gmt"),
        "BIO_ANALYSIS_IMAGE": "analysis@sha256:" + "a" * 64,
        "BIO_PROVIDER_IDENTITY": "synthetic-test-provider",
        "BIO_RESPONSES_ENDPOINT": "https://example.invalid/v1/responses",
    }
    for key, value in bindings.items():
        monkeypatch.setenv(key, value)
    return bindings


@pytest.fixture
def bundle(tmp_path):
    return native.bundle.__wrapped__(tmp_path)


def test_actual_yaml_schema_and_cli(environment):
    study = pipeline.load_study(PACKET / "study.yaml")
    assert study.allocation.max_tool_attempts == 20
    assert study.retrieval.max_attempts == 3
    assert study.retrieval.sources["kegg"].license_accepted is False
    assert pipeline.execute(study, "validate", "pilot")["planned_tasks"]["main"] == 600
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "examples.bio.minicell.allocation.pipeline",
            "--config",
            str(PACKET / "study.yaml"),
            "validate",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert json.loads(completed.stdout)["status"] == "schema_and_runtime_verified"
    receipts = list((Path(study.run_root) / "command-receipts").glob("*.json"))
    assert len(receipts) == 1
    assert json.loads(receipts[0].read_text())["status"] == "completed"


def test_yaml_rejects_duplicate_unknown_and_missing(environment, tmp_path, monkeypatch):
    duplicate = tmp_path / "duplicate.yaml"
    duplicate.write_text("version: 1\nversion: 2\n")
    with pytest.raises(ValueError, match="duplicate YAML key"):
        load_yaml(duplicate)
    value = load_yaml(PACKET / "study.yaml")
    value["allocation"]["allocation_rounds"] = 99
    changed = tmp_path / "changed.yaml"
    changed.write_text(yaml.safe_dump(value))
    with pytest.raises(ValueError, match="Extra inputs"):
        pipeline.load_study(changed)
    monkeypatch.delenv("BIO_BANK_SOURCE")
    with pytest.raises(ValueError, match="set BIO_BANK_SOURCE"):
        pipeline.load_study(PACKET / "study.yaml")
    with pytest.raises(ValueError, match="credential"):
        bind_environment("${BIO_API_KEY}")


def test_runtime_and_script_tampering(environment, tmp_path):
    with pytest.raises(ValueError, match="checkout differs"):
        runtime.bootstrap(tmp_path)
    study = pipeline.load_study(PACKET / "study.yaml")
    recipe = pipeline.recipe_identity(study)
    runtime.verify_scripts(recipe)
    recipe["runtime_files"]["examples/bio/minicell/allocation/grade.py"] = "0" * 64
    with pytest.raises(ValueError, match="source files changed"):
        runtime.verify_scripts(recipe)


def test_relative_input_paths_are_rejected(environment, monkeypatch):
    monkeypatch.setenv("BIO_BANK_SOURCE", "relative/state")
    with pytest.raises(ValueError, match="must be absolute"):
        pipeline.load_study(PACKET / "study.yaml")


def test_train_file_changed_after_preparation_is_rejected(bundle, tmp_path):
    _, cfg = bundle
    root = tmp_path / "study"
    train = tmp_path / "train.pq"
    train.write_bytes(b"synthetic changed TRAIN export")
    pipeline.publish(root / "pilot-selection.json", {"train_sha256": "0" * 64})
    study = SimpleNamespace(run_root=str(root), inputs=SimpleNamespace(train_parquet=str(train)))
    with pytest.raises(ValueError, match="TRAIN source changed"):
        pipeline.verified_bank(study, cfg)


@pytest.mark.parametrize("failure", ["truth_inside_controller", "modified_script"])
def test_grading_cli_refuses_contaminated_or_changed_inputs(environment, tmp_path, failure):
    study = pipeline.load_study(PACKET / "study.yaml")
    recipe = pipeline.recipe_identity(study)
    truth = tmp_path / "protected-truth.pq"
    if failure == "truth_inside_controller":
        truth = Path(study.run_root) / "truth.pq"
        expected = "must stay outside"
    else:
        recipe["runtime_files"]["examples/bio/minicell/allocation/grade.py"] = "0" * 64
        expected = "source files changed"
    pipeline.publish(Path(study.run_root) / "recipe.lock.json", recipe)
    spec = tmp_path / "grading.yaml"
    spec.write_text(
        yaml.safe_dump(
            {
                "version": 1,
                "checkout": str(CHECKOUT),
                "run_root": study.run_root,
                "truth": str(truth),
                "evaluator": str(tmp_path / "evaluator.py"),
                "output_root": str(tmp_path / "grading"),
            }
        )
    )
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "examples.bio.minicell.allocation.grade",
            "--config",
            str(spec),
            "--stage",
            "main",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0 and expected in result.stderr
    assert not (tmp_path / "grading").exists()


def test_canonical_prompt_markers_do_not_override_hash(tmp_path, monkeypatch):
    from examples.bio.minicell import assets

    prompt = tmp_path / "assets/prompts/HALLMARK_SYNTHETIC.txt"
    prompt.parent.mkdir(parents=True)
    text = "1353 TRAIN examples\nReturn ONLY a CSV\n"
    prompt.write_text(text)
    canonical = {
        "phenotype_ids": ["HALLMARK_SYNTHETIC"],
        "asset_sha256": {
            "assets/prompts/HALLMARK_SYNTHETIC.txt": hashlib.sha256(text.encode()).hexdigest()
        },
    }
    monkeypatch.setattr(assets, "frozen", lambda: canonical)
    audit.canonical_assets(tmp_path / "assets")
    prompt.write_text("1353 fabricated examples\nReturn ONLY a CSV\n")
    with pytest.raises(ValueError):
        audit.canonical_assets(tmp_path / "assets")


@pytest.mark.parametrize("damage", ["missing", "changed", "unsealed_response"])
def test_sealed_episode_requires_all_purchased_blobs(bundle, tmp_path, damage):
    bank, cfg = bundle
    root = tmp_path / "episode"
    result = native.run_episode(
        cfg, bank, root, phenotype=cfg.pilot_phenotypes[0], repeat=0, arm="F"
    )
    assert result["logical_state_calls"] == 11
    assert result["logical_candidate_cells"] == 1200
    audited = audit.audit_episode(root, sealed=True)
    assert audited["tool_responses"] >= 11
    assert audited["artifacts"]
    ref = next(iter(audited["artifacts"]))
    blob = root / "artifacts" / ref[:2] / ref
    if damage == "missing":
        blob.unlink()
    elif damage == "changed":
        blob.write_bytes(b"corrupted synthetic purchase")
    else:
        extra = root / "tools/extra/response.json"
        extra.parent.mkdir()
        extra.write_text('{"artifacts": []}')
    with pytest.raises(ValueError):
        audit.audit_episode(root, sealed=True)


def queued_request(cfg, queue):
    from examples.bio.minicell.allocation.config import save

    save(
        queue / "request-1/request.json",
        {
            "model": cfg.planner.model,
            "reasoning": {"effort": cfg.planner.reasoning_effort},
            "tool_choice": "required",
            "parallel_tool_calls": False,
        },
    )


def test_transport_preserves_raw_reasoning_without_replaying(bundle, tmp_path, monkeypatch):
    from examples.bio.minicell.allocation.config import read

    _, cfg = bundle
    queue = tmp_path / "queue"
    queued_request(cfg, queue)
    events = [
        {"type": "response.reasoning_summary_text.delta", "delta": "synthetic reasoning trace"},
        {
            "type": "response.completed",
            "response": {
                "status": "completed",
                "model": cfg.planner.model,
                "usage": {"total_tokens": 42},
                "output": [
                    {
                        "type": "function_call",
                        "name": "record_plan",
                        "arguments": '{"plan":"synthetic"}',
                    }
                ],
            },
        },
    ]
    stream = b"".join(b"data: " + json.dumps(event).encode() + b"\n\n" for event in events)
    calls = []

    def send(request, timeout):
        calls.append(request.full_url)
        return io.BytesIO(stream)

    monkeypatch.setattr("urllib.request.urlopen", send)
    monkeypatch.setenv("OPENAI_API_KEY", "not-a-real-test-key")
    study = SimpleNamespace(
        execution=SimpleNamespace(provider_endpoint="https://example.invalid/responses")
    )
    result = pipeline.transport(study, cfg, queue)
    assert result["usage"]["charged_tokens"] == 42
    assert pipeline.transport(study, cfg, queue)["serviced"] is None
    assert len(calls) == 1
    raw = next((queue / "provider-streams").glob("*.sse"))
    assert raw.read_bytes() == stream
    assert b"not-a-real-test-key" not in raw.read_bytes()
    assert read(raw.with_suffix(".json"))["stream_sha256"] == hashlib.sha256(stream).hexdigest()
    assert raw.stat().st_mode & 0o777 == 0o600
    assert len(audit.audit_provider_queue(cfg, queue)["streams"]) == 1
    receipt = queue / "request-1/response.json"
    original = read(receipt)
    from examples.bio.minicell.allocation.config import save

    save(receipt, {**original, "usage": {"total_tokens": 0}})
    with pytest.raises(ValueError, match="differs from original stream"):
        audit.audit_provider_queue(cfg, queue)
    save(receipt, original)
    raw.write_bytes(b"changed provider trace")
    with pytest.raises(ValueError, match="provider stream changed"):
        audit.audit_provider_queue(cfg, queue)


def test_unknown_provider_outcome_reserves_budget_without_resend(bundle, tmp_path, monkeypatch):
    _, cfg = bundle
    queue = tmp_path / "queue"
    queued_request(cfg, queue)
    calls = []

    def fail(request, timeout):
        calls.append(request.full_url)
        raise TimeoutError("synthetic network uncertainty")

    monkeypatch.setattr("urllib.request.urlopen", fail)
    monkeypatch.setenv("OPENAI_API_KEY", "not-a-real-test-key")
    study = SimpleNamespace(
        execution=SimpleNamespace(provider_endpoint="https://example.invalid/responses")
    )
    with pytest.raises(TimeoutError):
        pipeline.transport(study, cfg, queue)
    with pytest.raises(ValueError, match="unsettled"):
        pipeline.transport(study, cfg, queue)
    from examples.bio.minicell.allocation.transport import usage

    assert usage(queue, cfg)["unknown_reserved_tokens"] == cfg.planner.max_request_tokens
    assert len(calls) == 1


@pytest.mark.parametrize(
    "error", [ConnectionResetError("reset"), TimeoutError("late"), IncompleteRead(b"")]
)
@pytest.mark.parametrize("settled", [False, True])
def test_provider_disconnect_settlement(bundle, tmp_path, monkeypatch, error, settled):
    from examples.bio.minicell.allocation.config import read

    _, cfg = bundle
    queue = tmp_path / "queue"
    queued_request(cfg, queue)
    event = {
        "type": "response.completed",
        "response": {
            "status": "completed",
            "model": cfg.planner.model,
            "usage": {"total_tokens": 42},
            "output": [{"type": "function_call", "name": "state_predict", "arguments": "{}"}],
        },
    }
    if not settled:
        event = {"type": "response.created", "response": {"model": cfg.planner.model}}
    line = b"data: " + json.dumps(event).encode() + b"\n"

    class DisconnectedStream(io.BytesIO):
        def __iter__(self):
            yield line
            raise error

    calls = []

    def send(*_args, **_kwargs):
        calls.append(1)
        return DisconnectedStream()

    monkeypatch.setattr("urllib.request.urlopen", send)
    monkeypatch.setenv("OPENAI_API_KEY", "not-a-real-test-key")
    study = SimpleNamespace(
        execution=SimpleNamespace(provider_endpoint="https://example.invalid/responses")
    )
    if not settled:
        from examples.bio.minicell.allocation.transport import usage

        with pytest.raises(type(error)):
            pipeline.transport(study, cfg, queue)
        assert not (queue / "request-1/response.json").exists()
        assert usage(queue, cfg)["known_tokens"] == 0
        assert usage(queue, cfg)["unknown_reserved_tokens"] == cfg.planner.max_request_tokens
        with pytest.raises(ValueError, match="unsettled"):
            pipeline.transport(study, cfg, queue)
        assert calls == [1]
        return
    result = pipeline.transport(study, cfg, queue)
    assert result["usage"]["known_tokens"] == 42
    assert result["usage"]["unknown_attempts"] == 0
    assert read(queue / "request-1/response.json")["status"] == "completed"
    raw = next((queue / "provider-streams").glob("*.sse"))
    assert raw.read_bytes() == line
    assert read(raw.with_suffix(".json"))["trailing_read_error"] == type(error).__name__
    assert len(audit.audit_provider_queue(cfg, queue)["streams"]) == 1
    assert pipeline.transport(study, cfg, queue)["serviced"] is None
    assert calls == [1]


def test_partial_collect_retry_then_artifact_damage_blocks_collection(
    bundle, tmp_path, monkeypatch
):
    from examples.bio.minicell.allocation import report
    from examples.bio.minicell.allocation.config import read

    bank, cfg = bundle
    root = tmp_path / "study"
    tasks = [{"phenotype": cfg.pilot_phenotypes[0], "repeat": 0, "arm": arm} for arm in ("F", "G")]
    monkeypatch.setattr(pipeline, "read_runtime", lambda study: cfg)
    monkeypatch.setattr(pipeline, "verified_bank", lambda study, config: bank)
    monkeypatch.setattr(report, "task_matrix", lambda config, stage: tasks)
    monkeypatch.setattr(
        "examples.bio.minicell.allocation.config.task_matrix", lambda config, stage: tasks
    )
    study = SimpleNamespace(run_root=str(root), execution=SimpleNamespace(task_limit=1))
    assert pipeline.execute(study, "matrix", "pilot")["tasks"] == 2
    assert pipeline.execute(study, "run", "pilot")["status"] == "task_limit"
    with pytest.raises(ValueError, match="incomplete"):
        pipeline.execute(study, "collect", "pilot")
    assert not (root / "pilot/collection.json").exists()
    assert len(list((root / "pilot/collection-snapshots").glob("*.seal.json"))) == 1
    assert pipeline.execute(study, "run", "pilot")["status"] == "complete"
    assert pipeline.execute(study, "collect", "pilot")["completed"] == 2
    assert pipeline.execute(study, "audit", "pilot")["verified_episodes"] == 2
    episode = root / "pilot/runs/F/0" / cfg.pilot_phenotypes[0]
    audited = audit.audit_episode(episode, sealed=True)
    ref = next(iter(audited["artifacts"]))
    (episode / "artifacts" / ref[:2] / ref).unlink()
    with pytest.raises(ValueError):
        pipeline.execute(study, "collect", "pilot")
    assert read(root / "pilot/collection.json")["completed"] == 2


def test_json_yaml_identity_and_shared_allocation_validation(bundle, tmp_path):
    from examples.bio.minicell.allocation.config import Allocation, Config, digest, load_config

    _, cfg = bundle
    legacy = cfg.model_dump(
        mode="json", exclude={"engineering_acceptance", "acceptance_prompt_sha256"}
    )
    assert cfg.identity() == digest(legacy)
    for ext, data in [("json", json.dumps(legacy)), ("yaml", yaml.safe_dump(legacy))]:
        path = tmp_path / ("config." + ext)
        path.write_text(data)
        assert load_config(path).identity() == cfg.identity()
    for model, values in [(Allocation, {}), (Config, legacy)]:
        with pytest.raises(ValueError, match="bijectively"):
            model.model_validate({**values, "repeat_to_rng_group": [0, 0, 2]})


def test_native_resume_and_collect_reject_blob_damage(bundle, tmp_path, monkeypatch):
    from examples.bio.minicell.allocation import report
    from examples.bio.minicell.allocation.config import read

    bank, cfg = bundle
    task = {"phenotype": cfg.pilot_phenotypes[0], "repeat": 0, "arm": "F"}
    runs = tmp_path / "main/runs"
    episode = runs / "F/0" / task["phenotype"]
    native.run_episode(cfg, bank, episode, **task)
    monkeypatch.setattr(report, "task_matrix", lambda *_: [task])
    output = tmp_path / "main/collection.json"
    report.collect(cfg, runs, "main", output)
    audited = audit.audit_episode(episode, sealed=True)
    blob_id = next(iter(audited["artifacts"]))
    (episode / "artifacts" / blob_id[:2] / blob_id).write_bytes(b"changed")
    with pytest.raises(ValueError):
        native.run_episode(cfg, bank, episode, **task)
    with pytest.raises(ValueError):
        report.collect(cfg, runs, "main", tmp_path / "second.json")
    with pytest.raises(ValueError):
        audit.audit_collection(cfg, output)
    assert read(output)["completed"] == 1


def test_engineering_config_cannot_be_collected_or_scored(bundle, tmp_path):
    from examples.bio.minicell.allocation.config import Config
    from examples.bio.minicell.allocation.report import collect
    from examples.bio.minicell.assets import sha

    bank, cfg = bundle
    raw = cfg.model_dump()
    raw.update(
        engineering_acceptance="tool_integration_v1",
        acceptance_prompt_sha256=hashlib.sha256(
            prompt_resource("domains.bio.minicell.tool_acceptance", suffix=".txt").read_bytes()
        ).hexdigest(),
    )
    engineering = Config.model_validate(raw)
    assert engineering.identity() != cfg.identity()
    with pytest.raises(ValueError, match="engineering acceptance"):
        collect(engineering, tmp_path, "main", tmp_path / "out.json")
    from examples.bio.minicell.allocation.config import save
    from examples.bio.minicell.allocation.report import grade

    collection = tmp_path / "engineering.json"
    save(collection, {"config_sha256": engineering.identity()})
    save(collection.with_suffix(".seal.json"), {"collection_sha256": sha(collection)})
    with pytest.raises(ValueError, match="cannot be graded"):
        grade(
            engineering,
            collection,
            tmp_path / "absent-evaluator",
            tmp_path / "absent-truth",
            tmp_path / "grade",
        )
    with pytest.raises(ValueError, match="prompt changed"):
        Config.model_validate({**raw, "acceptance_prompt_sha256": "0" * 64})


def test_native_bank_export_checks_canonical_prompt_first(tmp_path, monkeypatch):
    from examples.bio.minicell.allocation.bank import export_bank

    def reject(_):
        raise ValueError("canonical TRAIN rejection")

    monkeypatch.setattr(audit, "canonical_assets", reject)
    with pytest.raises(ValueError, match="canonical TRAIN"):
        export_bank(tmp_path / "source", tmp_path / "assets", tmp_path / "bank")
    assert not (tmp_path / "bank").exists()


def test_canonical_train_preserves_only_exact_tie_permutations(tmp_path, monkeypatch):
    import pandas as pd

    from examples.bio.minicell import assets
    from examples.bio.minicell.prompts import build_prompt

    phenotype = assets.frozen()["phenotype_ids"][0]
    train = pd.DataFrame(
        {
            "pert": [f"TRAIN_{i}" for i in range(1353)],
            "pheno": phenotype,
            "mean_diff": 0.0,
            "split-1": "train",
        }
    )
    generated = build_prompt(train, phenotype)
    before, table = generated.split("gene,effect_size,is_hit\n", 1)
    rows, after = table.split("\n\n", 1)
    lines = rows.splitlines()
    lines[0], lines[1] = lines[1], lines[0]
    original = before + "gene,effect_size,is_hit\n" + "\n".join(lines) + "\n\n" + after
    prompt = tmp_path / "assets/prompts" / f"{phenotype}.txt"
    prompt.parent.mkdir(parents=True)
    prompt.write_text(original, encoding="utf-8")
    expected = hashlib.sha256(original.encode()).hexdigest()
    monkeypatch.setattr(
        assets,
        "frozen",
        lambda: {
            "phenotype_ids": [phenotype],
            "prompt_text_sha256": {phenotype: expected},
            "asset_sha256": {f"assets/prompts/{phenotype}.txt": expected},
        },
    )
    assert audit.canonical_train(train, tmp_path / "assets")["exact_tie_order_differences"] == [
        phenotype
    ]
    # Same rounded CSV, but canonical rank now violates full-precision TRAIN values.
    train.loc[train.pert == lines[-1].split(",")[0], "mean_diff"] = 0.000001
    with pytest.raises(ValueError, match="TRAIN export differs"):
        audit.canonical_train(train, tmp_path / "assets")
    assert prompt.read_text(encoding="utf-8") == original


def test_runtime_identity_covers_canonical_apollo_owners():
    from pathlib import Path

    from examples.bio.minicell.allocation.runtime import source_identity

    checkout = Path(__file__).resolve().parents[4]
    identity = source_identity(checkout)
    for path in (
        "alphaapollo/domains/bio/chemistry.py",
        "alphaapollo/tool_execution/session.py",
        "alphaapollo/records/workflow/models.py",
        "alphaapollo/records/workflow/storage.py",
        "alphaapollo/records/workflow/checkpoints.py",
        "alphaapollo/records/workflow/summary.py",
        "alphaapollo/workflows/setup/composition.py",
    ):
        assert path in identity
        assert len(identity[path]) == 64
    assert not any(path.startswith("alphaapollo/common/") for path in identity)
