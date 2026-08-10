# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""WorkflowConfig: versioned, fail-loud loading and validation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from alphaapollo.reasoning.workflows.config import (
    WorkflowConfigError,
    config_digest,
    feedback_mode_for_condition,
    load_config,
    parse_config,
)

_MINIMAL = {
    "version": 1,
    "kind": "vanilla",
    "solver": {"backend": "fake"},
    "verifier": {"backend": "fake"},
    "tools": {"solver": ["python_code"], "verifier": []},
    "evaluation": {"conditions": ["no_tool", "python_code"], "k": 4},
}


def test_parse_minimal_ok() -> None:
    config = parse_config(_MINIMAL)
    assert config.kind == "vanilla"
    assert config.tools.solver == ("python_code",)
    assert config.evaluation.k == 4
    assert config.verifier.kind == "llm_as_judge"
    assert config.verifier.lean4.solver_max_tokens is None


def test_parse_lean4_verifier_config() -> None:
    config = parse_config(
        {
            **_MINIMAL,
            "verifier": {
                "kind": "lean4",
                "lean4": {
                    "image": "lean:test",
                    "command": ["lake", "env", "lean"],
                    "workdir": "/formal",
                    "timeout_s": 12,
                    "proof_placeholder": "__PROOF__",
                    "solver_max_tokens": 256_000,
                },
            },
        }
    )
    assert config.verifier.kind == "lean4"
    assert config.verifier.lean4.command == ("lake", "env", "lean")
    assert config.verifier.lean4.proof_placeholder == "__PROOF__"
    assert config.verifier.lean4.solver_max_tokens == 256_000


def test_unknown_verifier_kind_rejected() -> None:
    with pytest.raises(WorkflowConfigError, match="verifier kind"):
        parse_config({**_MINIMAL, "verifier": {"kind": "oracle"}})


def test_invalid_lean4_timeout_rejected() -> None:
    with pytest.raises(WorkflowConfigError, match="lean4.timeout_s"):
        parse_config(
            {
                **_MINIMAL,
                "verifier": {"kind": "lean4", "lean4": {"timeout_s": 0}},
            }
        )


def test_invalid_lean4_solver_max_tokens_rejected() -> None:
    with pytest.raises(WorkflowConfigError, match="lean4.solver_max_tokens"):
        parse_config(
            {
                **_MINIMAL,
                "verifier": {
                    "kind": "lean4",
                    "lean4": {"solver_max_tokens": 0},
                },
            }
        )


def test_unknown_version_rejected() -> None:
    with pytest.raises(WorkflowConfigError, match="version"):
        parse_config({**_MINIMAL, "version": 2})


def test_unknown_top_key_rejected() -> None:
    with pytest.raises(WorkflowConfigError, match="unknown config keys"):
        parse_config({**_MINIMAL, "bogus": 1})


def test_unknown_role_key_rejected() -> None:
    with pytest.raises(WorkflowConfigError, match="unknown solver keys"):
        parse_config({**_MINIMAL, "solver": {"backend": "fake", "typo": 1}})


def test_unknown_backend_rejected() -> None:
    with pytest.raises(WorkflowConfigError, match="unknown backend"):
        parse_config({**_MINIMAL, "solver": {"backend": "wat"}})


def test_openai_backend_requires_base_url() -> None:
    with pytest.raises(WorkflowConfigError, match="base_url"):
        parse_config({**_MINIMAL, "solver": {"backend": "openai_compatible"}})


def test_unknown_condition_rejected() -> None:
    with pytest.raises(WorkflowConfigError, match="unknown condition"):
        parse_config({**_MINIMAL, "evaluation": {"conditions": ["telepathy"]}})


def test_feedback_ablation_conditions_are_valid_and_resolve_modes() -> None:
    config = parse_config(
        {
            **_MINIMAL,
            "evaluation": {
                "conditions": [
                    "python_code",
                    "python_code_generic_feedback",
                    "python_code_missing_feedback",
                ]
            },
        }
    )
    assert config.evaluation.conditions[-2:] == (
        "python_code_generic_feedback",
        "python_code_missing_feedback",
    )
    assert feedback_mode_for_condition("python_code") == "differentiated"
    assert feedback_mode_for_condition("python_code_generic_feedback") == "generic"
    assert feedback_mode_for_condition("python_code_missing_feedback") == "missing"


def test_unknown_tool_rejected() -> None:
    with pytest.raises(WorkflowConfigError, match="unknown tool"):
        parse_config({**_MINIMAL, "tools": {"solver": ["rm_rf"]}})


def test_python_code_condition_without_tools_fails_loud() -> None:
    # The one footgun the honesty rule can't catch: python_code granted no tools
    # runs a byte-identical experiment to no_tool.
    with pytest.raises(WorkflowConfigError, match="grants no tools"):
        parse_config(
            {
                **_MINIMAL,
                "tools": {"solver": [], "verifier": []},
                "evaluation": {"conditions": ["no_tool", "python_code"]},
            }
        )


def test_python_code_condition_rejects_lean4_only_verifier_tools() -> None:
    # Lean4 runs in its kernel sandbox and cannot receive an LLM tool grant.  With
    # no solver grant, python_code would otherwise be identical to no_tool.
    with pytest.raises(WorkflowConfigError, match="Lean4 verifier tool grants are ineffective"):
        parse_config(
            {
                **_MINIMAL,
                "verifier": {"kind": "lean4"},
                "tools": {"solver": [], "verifier": ["python_code"]},
                "evaluation": {"conditions": ["no_tool", "python_code"]},
            }
        )


def test_python_feedback_condition_rejects_public_tools_without_python() -> None:
    with pytest.raises(WorkflowConfigError, match="grants no Python tool"):
        parse_config(
            {
                **_MINIMAL,
                "tools": {"solver": ["bash"], "verifier": []},
                "evaluation": {"conditions": ["python_code_generic_feedback"]},
            }
        )


def test_scalar_tool_grant_is_wrapped() -> None:
    # A single `--set tools.solver=python_code` arrives as a bare string; it must not
    # be iterated character by character.
    config = parse_config({**_MINIMAL, "tools": {"solver": "python_code", "verifier": []}})
    assert config.tools.solver == ("python_code",)


def test_scalar_condition_is_wrapped() -> None:
    config = parse_config(
        {**_MINIMAL, "tools": {"solver": ["python_code"]}, "evaluation": {"conditions": "no_tool"}}
    )
    assert config.evaluation.conditions == ("no_tool",)


def test_nonpositive_tool_timeout_rejected() -> None:
    with pytest.raises(WorkflowConfigError, match="timeout_s"):
        parse_config({**_MINIMAL, "tools": {"solver": ["python_code"], "timeout_s": 0}})


def test_digest_is_stable_and_key_independent() -> None:
    a = parse_config(_MINIMAL)
    b = parse_config({**_MINIMAL, "solver": {"backend": "fake", "api_key": "secret"}})
    # api_key is excluded from run identity, so the digest is unchanged by it.
    assert config_digest(a) == config_digest(b)
    c = parse_config({**_MINIMAL, "max_rounds": 3})
    assert config_digest(a) != config_digest(c)


def test_digest_ignores_dormant_lean_config_but_tracks_lean_selection() -> None:
    llm = parse_config(_MINIMAL)
    llm_with_dormant_lean = parse_config(
        {
            **_MINIMAL,
            "verifier": {
                "backend": "fake",
                "lean4": {"image": "ignored:latest", "solver_max_tokens": 1234},
            },
        }
    )
    lean = parse_config({**_MINIMAL, "verifier": {"kind": "lean4"}})

    assert config_digest(llm_with_dormant_lean) == config_digest(llm)
    assert config_digest(lean) != config_digest(llm)


def test_load_json_and_yaml_roundtrip(tmp_path: Path) -> None:
    json_path = tmp_path / "c.json"
    json_path.write_text(json.dumps(_MINIMAL), encoding="utf-8")
    from_json = load_config(json_path)
    assert from_json.evaluation.k == 4

    pytest.importorskip("yaml")
    import yaml

    yaml_path = tmp_path / "c.yaml"
    yaml_path.write_text(yaml.safe_dump(_MINIMAL), encoding="utf-8")
    from_yaml = load_config(yaml_path)
    assert config_digest(from_json) == config_digest(from_yaml)
