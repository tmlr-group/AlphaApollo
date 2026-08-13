"""The verl export against the pinned verl reader.

Two layers, because verl's own reader pulls in ray, torch, and transformers:

* the first loads our Parquet exactly the way ``RLHFDataset._read_files_and_tokenize``
  does and asserts the row satisfies every key ``RLHFDataset.__getitem__`` reads, so it
  needs only ``datasets``;
* the second runs the pinned ``RLHFDataset`` itself.

Neither substitutes a stand-in for verl. When a layer's dependencies are absent it
skips, so the suite never reports a contract as verified when it was not checked.
A skip is only honest where the dependencies are genuinely optional, so setting
``ALPHAAPOLLO_REQUIRE_VERL_READER=1`` turns every skip here into a failure. CI sets it
on the job that installs verl's stack, which is what stops these layers from quietly
skipping there and reporting green.

The field list is read from the pinned source rather than restated here, so this fails
if the submodule moves to a commit that reads different keys.
"""

from __future__ import annotations

import importlib
import os
import re
from pathlib import Path
from types import ModuleType

import pytest

from alphaapollo.data_preprocess import read_prepared
from alphaapollo.data_preprocess.export import VerlTarget

SYSTEM_PROMPT = "Reason step by step."
_VERL_ROOT = Path(__file__).resolve().parents[2] / "third_party" / "verl"
_RL_DATASET = _VERL_ROOT / "verl" / "utils" / "dataset" / "rl_dataset.py"
_REQUIRED = os.environ.get("ALPHAAPOLLO_REQUIRE_VERL_READER") == "1"


def _require(module: str, reason: str) -> ModuleType:
    if _REQUIRED:
        return importlib.import_module(module)
    return pytest.importorskip(module, reason=reason)


def _pinned_getitem_source() -> str:
    if not _RL_DATASET.is_file():
        if _REQUIRED:
            pytest.fail(f"third_party/verl is not initialised: {_RL_DATASET} is missing")
        pytest.skip("third_party/verl is not initialised")
    text = _RL_DATASET.read_text(encoding="utf-8")
    start = text.index("def __getitem__")
    return text[start : text.index("\n    def ", start + 1)]


def _exported_parquet(tmp_path: Path) -> Path:
    _require("pyarrow", reason="writing Parquet needs pyarrow")
    target = VerlTarget(system_prompt=SYSTEM_PROMPT)
    rows = target.rows(read_prepared("aime2026_30"))
    return target.write(rows, tmp_path / "train.parquet")


def test_rows_carry_every_key_the_pinned_reader_dereferences(tmp_path: Path) -> None:
    """Read the required keys off the pinned source instead of restating them."""

    source = _pinned_getitem_source()
    referenced = set(re.findall(r"row_dict\[[\"'](\w+)[\"']\]", source))
    read_back = set(re.findall(r"row_dict\.get\([\"'](\w+)[\"']", source))
    # Keys the reader writes rather than reads, so a row is not required to supply them.
    produced = {"raw_prompt", "dummy_tensor", "index", "tools_kwargs", "interaction_kwargs"}

    required = (referenced | read_back) - produced
    row = VerlTarget(system_prompt=SYSTEM_PROMPT).rows(read_prepared("aime2026_30"))[0]
    assert required, "failed to parse any keys from the pinned reader"
    assert required <= set(row), sorted(required - set(row))


def test_export_loads_through_the_same_call_verl_makes(tmp_path: Path) -> None:
    """`_read_files_and_tokenize` loads Parquet through `datasets`; so does this."""

    datasets = _require("datasets", reason="loading Parquet the way verl does needs datasets")
    path = _exported_parquet(tmp_path)

    frame = datasets.load_dataset("parquet", data_files=str(path))["train"]
    assert len(frame) == 30

    row = frame[0]
    assert row["data_source"] == "aime2026_30"
    assert [message["role"] for message in row["prompt"]] == ["system", "user"]
    assert row["extra_info"]["index"] == 0
    assert row["reward_model"]["ground_truth"]
    # Gold reaches the reward side and never the prompt.
    assert all(row["reward_model"]["ground_truth"] not in m["content"] for m in row["prompt"])


def test_export_loads_through_the_pinned_rlhf_dataset(tmp_path: Path) -> None:
    """The full reader, when its training-stack dependencies are installed."""

    _require("verl", reason="verl needs ray/torch/transformers")
    from omegaconf import OmegaConf
    from verl.utils.dataset.rl_dataset import RLHFDataset

    path = _exported_parquet(tmp_path)
    config = OmegaConf.create(
        {
            "prompt_key": "prompt",
            "return_raw_chat": True,
            # Length filtering is the only step that needs a tokenizer.
            "filter_overlong_prompts": False,
            "cache_dir": str(tmp_path / "cache"),
        }
    )
    dataset = RLHFDataset(data_files=str(path), tokenizer=None, config=config)

    assert len(dataset) == 30
    item = dataset[0]
    assert item["data_source"] == "aime2026_30"
    assert [message["role"] for message in item["raw_prompt"]] == ["system", "user"]
    assert item["index"] == 0
