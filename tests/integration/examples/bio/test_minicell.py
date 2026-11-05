"""Mini_Cell protocol boundaries, using synthetic data and no provider calls."""

import json

import numpy as np
import pandas as pd
import pytest

from examples.bio.minicell import assets
from examples.bio.minicell.__main__ import compare
from examples.bio.minicell.bank import EpisodeTools
from examples.bio.minicell.grade import grade
from examples.bio.minicell.prompts import build_prompt, scores_valid
from examples.bio.minicell.replay import replay_episode


@pytest.fixture
def bundle(tmp_path, monkeypatch):
    config = assets.frozen()
    ids, phenos = config["candidate_ids"], config["phenotype_ids"]
    base = tmp_path / "assets"
    (base / "prompts").mkdir(parents=True)
    axes = {
        "test_ids": ids,
        "phenotype_ids": phenos,
        "gene_ids": [f"F{i}" for i in range(1694)],
        "train_ids": [f"TRAIN{i}" for i in range(60)],
    }
    (base / "axes.json").write_text(json.dumps(axes))
    bank = np.zeros((100, 6, 1694))
    bank[:, :, 0] = np.arange(6)
    np.save(tmp_path / "bank.npy", bank)
    coefficients = np.zeros((50, 1694))
    coefficients[:, 0] = 2
    np.savez(
        base / "head.npz",
        x_mean=np.zeros(1694),
        x_scale=np.ones(1694),
        coefficients=coefficients,
        intercept=np.ones(50),
    )
    rows = [{"gene": gene, "hit_score": i} for i, gene in enumerate(ids)]
    (base / "priors.json").write_text(json.dumps({p: rows for p in phenos}))
    (base / "prompts" / (phenos[0] + ".txt")).write_text("TRAIN examples\nReturn ONLY a CSV\n")
    config["asset_sha256"] = {
        p.relative_to(tmp_path).as_posix(): assets.sha(p)
        for p in tmp_path.rglob("*")
        if p.is_file()
    }
    monkeypatch.setattr(assets, "frozen", lambda: config)
    return tmp_path, config, rows


def test_five_round_budget_and_diagnostics_are_read_only(bundle):
    root, config, _ = bundle
    episode = EpisodeTools(root, config["phenotype_ids"][0])
    candidate = episode.ids[0]
    assert episode.snapshot()[0]["block_sampling_sd"] is None
    for _ in range(5):
        episode.append(episode.ids[:4])
    before = episode.count.copy()
    assert episode.snapshot()[0]["predicted_effect"] == 6
    assert episode.snapshot()[0]["target_cells"] == 48
    assert episode.count.sum() == 120
    for name, extra in [
        ("anndata_qc", {}),
        ("feature_lookup", {"genes": ["F0", "ABSENT"]}),
        ("signed_gene_effects", {"limit": 2}),
        ("analysis_evidence_query", {}),
    ]:
        json.dumps(episode.diagnostic(name, {"candidate": candidate, **extra}), allow_nan=False)
        np.testing.assert_array_equal(episode.count, before)
    with pytest.raises(ValueError, match="Five-round"):
        episode.append(episode.ids[:4])


@pytest.mark.parametrize("kind", ["duplicates", "unknown", "future", "path", "unapproved"])
def test_invalid_tool_access_does_not_consume_budget(bundle, kind):
    root, config, _ = bundle
    episode = EpisodeTools(root, config["phenotype_ids"][0])
    candidate = episode.ids[0]
    with pytest.raises(ValueError):
        if kind == "duplicates":
            episode.append([candidate] * 4)
        elif kind == "unknown":
            episode.append(episode.ids[:3] + ["UNKNOWN"])
        else:
            args = {"candidate": candidate}
            if kind == "future":
                args["ordinal"] = 5
            if kind == "path":
                args["path"] = "truth.pq"
            episode.diagnostic(
                "unapproved" if kind == "unapproved" else "analysis_evidence_query", args
            )
    assert episode.count.sum() == 100 and episode.round == 0


def test_tampered_bank_is_rejected(bundle):
    root, config, _ = bundle
    with (root / "bank.npy").open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="hash mismatch"):
        EpisodeTools(root, config["phenotype_ids"][0])


@pytest.mark.parametrize("arm", ["R", "S", "T"])
def test_replay_forces_main_action_then_final_csv(bundle, arm):
    root, config, rows = bundle
    seen = []

    def respond(actual_arm, pheno, step, body):
        assert actual_arm == arm and body["reasoning"] == {"effort": "medium"}
        text = body["input"][0]["content"][0]["text"]
        assert text.startswith("TRAIN examples\n\n")
        assert "not measured experiments" in text
        seen.append(step)
        if step == 5:
            assert body["tool_choice"] == "none" and "tools" not in body
            calls = []
            text = "\n".join(f"{r['gene']},{r['hit_score']}" for r in rows)
        else:
            assert body["tool_choice"] == "required"
            assert len(body["tools"]) == (5 if arm == "T" else 1)
            args = {"scores": rows}
            if arm != "R":
                args["candidates"] = config["candidate_ids"][:4]
            calls = [
                {
                    "name": "record_review" if arm == "R" else "state_predict",
                    "arguments": json.dumps(args),
                }
            ]
            text = ""
        return {
            "status": "completed",
            "model": "gpt-6-astra",
            "usage": {"total_tokens": 10},
            "text": text,
            "calls": calls,
        }

    result = replay_episode(root, arm, config["phenotype_ids"][0], respond)
    assert seen == list(range(6))
    assert result["scores"] == rows and result["usage_tokens"] == 60
    assert result["logical_state_blocks"] == (0 if arm == "R" else 120)


@pytest.mark.parametrize("mutation", ["reverse", "nan", "boolean", "out_of_range", "missing"])
def test_scores_fail_closed(bundle, mutation):
    _, config, rows = bundle
    if mutation == "reverse":
        rows.reverse()
    elif mutation == "missing":
        rows.pop()
    else:
        rows[0]["hit_score"] = {"nan": float("nan"), "boolean": True, "out_of_range": 101}[mutation]
    with pytest.raises(ValueError):
        scores_valid(rows, config["candidate_ids"])


@pytest.mark.parametrize("bad", ["overlap", "test", "duplicate", "nonfinite"])
def test_prompt_rejects_leakage_and_invalid_train(bad):
    config = assets.frozen()
    pheno = config["phenotype_ids"][0]
    train = pd.DataFrame(
        {
            "pert": [f"TRAIN{i}" for i in range(1353)],
            "pheno": pheno,
            "mean_diff": np.arange(1353, dtype=float),
            "split-1": "train",
        }
    )
    if bad == "overlap":
        train.loc[0, "pert"] = config["candidate_ids"][0]
    elif bad == "test":
        train.loc[0, "split-1"] = "test"
    elif bad == "duplicate":
        train.loc[0, "pert"] = train.loc[1, "pert"]
    else:
        train.loc[0, "mean_diff"] = np.nan
    with pytest.raises(ValueError):
        build_prompt(train, pheno)


def test_grading_checks_seal_before_loading_truth(tmp_path, monkeypatch):
    def deny(*args, **kwargs):
        pytest.fail("Truth must not be read before a valid seal")

    monkeypatch.setattr(pd, "read_parquet", deny)
    with pytest.raises(FileNotFoundError):
        grade(tmp_path, tmp_path / "native.py", tmp_path / "truth.pq", tmp_path / "grading")


def test_compare_allows_only_mapper_rounding():
    compare({"predicted_effect": 0.1 + 1e-15}, {"predicted_effect": 0.1})
    with pytest.raises(ValueError):
        compare({"hit_score": 1.000000000001}, {"hit_score": 1.0})


@pytest.mark.parametrize("failure", ["wrong_model", "missing_action", "duplicate_action"])
def test_replay_rejects_invalid_response_before_next_request(bundle, failure):
    root, config, rows = bundle

    def respond(arm, pheno, step, body):
        assert step == 0
        action = {"name": "record_review", "arguments": json.dumps({"scores": rows})}
        return {
            "status": "completed",
            "model": "wrong" if failure == "wrong_model" else "gpt-6-astra",
            "usage": {"total_tokens": 10},
            "calls": [] if failure == "missing_action" else [action, action],
            "text": "",
        }

    with pytest.raises(ValueError):
        replay_episode(root, "R", config["phenotype_ids"][0], respond)


@pytest.mark.parametrize("failure", ["tampered", "missing", "extra"])
def test_seal_rejects_changed_episode_set(tmp_path, monkeypatch, failure):
    config = assets.frozen()
    records = {}
    for arm in config["arms"]:
        for pheno in config["phenotype_ids"]:
            name = f"episodes/{arm}/{pheno}.json"
            path = tmp_path / "collected" / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(
                json.dumps(
                    {
                        "arm": arm,
                        "pheno": pheno,
                        "responses": 6,
                        "logical_state_blocks": 0 if arm == "R" else 120,
                    }
                )
            )
            records[name] = assets.sha(path)
    seal = tmp_path / "collected/complete.json"
    seal.write_text(json.dumps({"episodes": 150, "responses": 900, "files": records}))
    config["asset_sha256"]["collected/complete.json"] = assets.sha(seal)
    monkeypatch.setattr(assets, "frozen", lambda: config)
    assert len(assets.sealed_episodes(tmp_path)) == 150
    target = tmp_path / "collected" / next(iter(records))
    if failure == "missing":
        target.unlink()
    elif failure == "extra":
        target.with_name("EXTRA.json").write_text("{}")
    else:
        target.write_text("{}")
    with pytest.raises(ValueError):
        assets.sealed_episodes(tmp_path)
