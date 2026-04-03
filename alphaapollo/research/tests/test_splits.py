"""Tests for held-out split generation."""
import json
import pytest
from pathlib import Path
from alphaapollo.research.sandbox.splits import generate_split, save_split, load_split


def test_split_produces_80_20():
    task_ids = [f"task_{i:03d}" for i in range(100)]
    split = generate_split(task_ids, held_out_frac=0.2, seed=42)
    assert len(split["train"]) == 80
    assert len(split["held_out"]) == 20
    assert set(split["train"]) | set(split["held_out"]) == set(task_ids)
    assert set(split["train"]) & set(split["held_out"]) == set()


def test_split_is_deterministic():
    task_ids = [f"task_{i:03d}" for i in range(50)]
    split1 = generate_split(task_ids, seed=42)
    split2 = generate_split(task_ids, seed=42)
    assert split1["train"] == split2["train"]
    assert split1["held_out"] == split2["held_out"]


def test_split_different_seeds_differ():
    task_ids = [f"task_{i:03d}" for i in range(50)]
    split1 = generate_split(task_ids, seed=42)
    split2 = generate_split(task_ids, seed=99)
    # Different seeds should produce different orderings (very likely with 50 items)
    assert split1["train"] != split2["train"]


def test_split_saves_to_file(tmp_path):
    task_ids = [f"task_{i:03d}" for i in range(20)]
    split = generate_split(task_ids, held_out_frac=0.2, seed=42)
    output_path = tmp_path / "test_split.json"
    save_split(split, output_path)
    assert output_path.exists()
    loaded = json.loads(output_path.read_text())
    assert "train" in loaded
    assert "held_out" in loaded
    assert len(loaded["train"]) == 16
    assert len(loaded["held_out"]) == 4


def test_load_split(tmp_path):
    split = {"train": ["a", "b", "c"], "held_out": ["d"]}
    path = tmp_path / "split.json"
    save_split(split, path)
    loaded = load_split(path)
    assert loaded["train"] == ["a", "b", "c"]
    assert loaded["held_out"] == ["d"]


def test_split_empty_input():
    split = generate_split([])
    assert split["train"] == []
    assert split["held_out"] == []


def test_split_small_dataset():
    task_ids = ["a", "b", "c"]
    split = generate_split(task_ids, held_out_frac=0.2, seed=42)
    assert len(split["held_out"]) >= 1  # At least 1 held out
    assert set(split["train"]) | set(split["held_out"]) == set(task_ids)


def test_split_creates_output_directory(tmp_path):
    task_ids = [f"task_{i}" for i in range(10)]
    split = generate_split(task_ids, seed=42)
    output_path = tmp_path / "nested" / "dir" / "split.json"
    save_split(split, output_path)
    assert output_path.exists()
