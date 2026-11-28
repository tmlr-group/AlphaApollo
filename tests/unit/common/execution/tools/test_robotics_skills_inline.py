"""S0 inline skills mechanism, identity coverage, and P1/General-Baseline invariants."""

from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from pathlib import Path

import pytest

from alphaapollo.domains.robotics.planning.methods._agentic.session import AgentEpisodeSession
from alphaapollo.domains.robotics.skills import (
    SKILLS_ROOT,
    discover_skills,
    inline_skills,
    skill_files,
    skills_identity,
)
from alphaapollo.domains.robotics.tools import default_toolset as dt
from alphaapollo.domains.robotics.tools._default_toolset.prompts import _SKILLS_INLINE_INTRO
from alphaapollo.workflows.config import ConfigError
from alphaapollo.workflows.setup.robotics import methods
from alphaapollo.workflows.setup.robotics._methods import workspace as method_workspace
from alphaapollo.workflows.setup.robotics.config import parse_robotics_run_config
from alphaapollo.workflows.setup.robotics.resources import validate_composition_config
from tests.integration.examples.robotics.test_robodojo_default_toolset_recipes import _compose_v1
from tests.integration.workflows.test_robodojo_evaluation import prepared as prepared

RUNS = Path("examples/robotics/configs/runs")


def _make_skill(root: Path, name: str, description: str, body: str, scripts: dict[str, str]):
    skill_dir = root / name
    (skill_dir / "scripts").mkdir(parents=True, exist_ok=True)
    (skill_dir / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: {description}\n---\n\n{body}\n",
        encoding="utf-8",
    )
    for filename, code in scripts.items():
        (skill_dir / "scripts" / filename).write_text(code, encoding="utf-8")
    return skill_dir


def test_skills_identity_covers_all_files_and_mode(tmp_path):
    _make_skill(
        tmp_path,
        "card_a",
        "Residual prior A.",
        "### Use when\n- Rigid pick.\n\n```python\nprint('ok')\n```",
        {"helper.py": "def f(x):\n    return x + 1\n"},
    )
    pull_id = skills_identity(tmp_path, mode="pull")
    inline_id = skills_identity(tmp_path, mode="inline")
    assert pull_id["mode"] == "pull"
    assert inline_id["mode"] == "inline"
    assert pull_id["names"] == inline_id["names"] == ["card_a"]
    assert pull_id["sha256"] != inline_id["sha256"]

    # Editing a helper file changes both pull and inline digests.
    (tmp_path / "card_a/scripts/helper.py").write_text("def f(x):\n    return x + 2\n")
    inline_id_2 = skills_identity(tmp_path, mode="inline")
    assert inline_id_2["sha256"] != inline_id["sha256"]

    with pytest.raises(ValueError, match="skills mode must be one of"):
        skills_identity(tmp_path, mode="invalid")


def test_inline_skills_demotes_top_headings_outside_fences_only(tmp_path):
    body = "# Title\n## Section\n```python\n# comment\nx = 1\n```\n### Sub"
    _make_skill(tmp_path, "demo", "Demo skill.", body, {"run.py": "pass\n"})
    entries = inline_skills(tmp_path)
    assert len(entries) == 1
    name, desc, rendered = entries[0]
    assert name == "demo" and desc == "Demo skill."
    assert "\n## " not in rendered and not rendered.startswith("## ")
    assert "#### Title" in rendered and "#### Section" in rendered
    assert "# comment\nx = 1" in rendered
    assert "### Sub" in rendered


def test_inline_prompt_rendering_validation_and_identity():
    card_a = dt.InlineSkill(
        name="card_a",
        description="First residual prior.",
        content="Trigger: rigid grasp.\n```python\nprint(1)\n```",
    )
    card_b = dt.InlineSkill(
        name="card_b",
        description="Second residual prior.",
        content="Trigger: tight place.\n```python\nprint(2)\n```",
    )
    p1 = dt.TOOLSET_PROGRAMS_ID
    base_prompt = dt.system_prompt(p1)
    inline_prompt = dt.system_prompt(p1, skills=[card_a, card_b])
    pull_prompt = dt.system_prompt(p1, skills=[("card_a", "First residual prior.")])

    assert dt.is_system_prompt(p1, base_prompt)
    assert dt.is_system_prompt(p1, inline_prompt)
    assert dt.is_system_prompt(p1, pull_prompt)
    assert "### card_a\nTrigger: rigid grasp." in inline_prompt
    assert "### card_b\nTrigger: tight place." in inline_prompt
    assert inline_prompt.index("### card_a") < inline_prompt.index("### card_b")
    assert "Read a skill's SKILL.md" not in inline_prompt

    # Tampering outside the inline Skills section is still refused.
    assert not dt.is_system_prompt(p1, inline_prompt + "\nExtra line.")
    assert not dt.is_system_prompt(
        p1, inline_prompt.replace("## Recover", "## Recover\n- Task hint.")
    )

    # Inline and pull identities differ and include inline content changes.
    id_base = dt.toolset_identity(p1)
    id_pull = dt.toolset_identity(p1, skills=[("card_a", "First residual prior.")])
    id_inline = dt.toolset_identity(p1, skills=[card_a])
    id_inline_changed = dt.toolset_identity(
        p1,
        skills=[dt.InlineSkill("card_a", "First residual prior.", "Changed body.")],
    )
    hashes = {
        id_base["sha256"],
        id_pull["sha256"],
        id_inline["sha256"],
        id_inline_changed["sha256"],
    }
    assert len(hashes) == 4
    assert id_inline["skills"] == ["card_a"]

    # Reject mixed pull + inline, H2 headings inside inline content, and general_tools=False.
    with pytest.raises(ValueError, match="cannot mix pull and inline"):
        dt.system_prompt(p1, skills=[("a", "b"), card_a])
    with pytest.raises(ValueError, match="without H2 headings"):
        dt.system_prompt(p1, skills=[dt.InlineSkill("a", "b", "ok\n## Inject")])
    with pytest.raises(ValueError, match="general tools"):
        dt.system_prompt(p1, general_tools=False, skills=[card_a])


def test_p1_invariants_when_skills_off_and_general_baseline_refuses_inline(
    prepared, monkeypatch, tmp_path
):
    """Invariant: skills off => P1 prompt, tool specs, ToolBehavior byte-identical to main;
    General Baseline refuses skills in both pull and inline modes."""

    monkeypatch.setattr(method_workspace, "PiFileTools", lambda node, package: None)
    raw_base = _compose_v1(monkeypatch, tmp_path, "robodojo_default_toolset_gpt.yaml")
    p1 = dt.TOOLSET_PROGRAMS_ID

    # Skills omitted vs enabled: False vs enabled: False with mode: inline => byte-identical.
    def _validate_raw(raw):
        cfg = parse_robotics_run_config(raw)
        validate_composition_config(cfg)
        return methods._validate_agent_method_options(cfg)

    spec_default = _validate_raw(deepcopy(raw_base))
    for off_cfg in ({}, {"enabled": False}, {"enabled": False, "mode": "inline"}):
        raw_off = deepcopy(raw_base)
        raw_off["driver"]["options"]["workspace"]["skills"] = off_cfg
        spec_off = _validate_raw(raw_off)
        assert spec_off.system_prompt == spec_default.system_prompt
        assert spec_off.toolset == p1
        assert spec_off.toolset_skills is None
        assert "skills" not in spec_off.workspace
        assert dt.SPECS_BY_TOOLSET[spec_off.toolset] == dt.SPECS_BY_TOOLSET[p1]
        assert dt.BEHAVIOR_BY_TOOLSET[spec_off.toolset] == dt.BEHAVIOR_BY_TOOLSET[p1]
        assert dt.toolset_identity(p1) == dt.toolset_identity(p1, skills=None)

    # P1 with inline mode builds valid prompt and preserves tool specs & ToolBehavior.
    raw_inline = deepcopy(raw_base)
    raw_inline["driver"]["options"]["workspace"]["skills"] = {
        "enabled": True,
        "mode": "inline",
        "names": ["pick_and_place"],
    }
    spec_inline = _validate_raw(raw_inline)
    assert spec_inline.workspace["skills"] == {"mode": "inline", "names": ["pick_and_place"]}
    assert dt.is_system_prompt(p1, spec_inline.system_prompt)
    assert "### pick_and_place" in spec_inline.system_prompt
    assert spec_inline.system_prompt != spec_default.system_prompt

    # General Baseline refuses skills in BOTH pull and inline modes.
    general = dt.TOOLSET_GENERAL_ID
    for skills_cfg in (
        {"enabled": True},
        {"enabled": True, "mode": "inline"},
        {"enabled": True, "mode": "inline", "names": ["pick_and_place"]},
    ):
        raw_gen = deepcopy(raw_base)
        raw_gen["driver"]["options"]["toolset"] = general
        raw_gen["driver"]["options"]["workspace"]["skills"] = skills_cfg
        with pytest.raises(ConfigError, match="has no skills"):
            _validate_raw(raw_gen)

    with pytest.raises(ValueError, match="has no skills"):
        dt.system_prompt(general, skills=[dt.InlineSkill("a", "b", "c")])

    with pytest.raises(ValueError, match="has no skills"):
        AgentEpisodeSession(
            adapter=None,
            load_artifact=lambda ref: b"",
            system_prompt=dt.system_prompt(general),
            prediction_horizon=50,
            replan_steps=10,
            max_vla_actions=15,
            tool_timeout_s=120,
            runtime_max_turns=None,
            quarantine=None,
            memory=None,
            tool_ids=dt.TOOL_IDS,
            perception_provider=None,
            perception_capabilities=None,
            perception_provider_identity=None,
            arm_names=("left", "right"),
            toolset=general,
            workspace={
                "image": raw_base["driver"]["options"]["workspace"]["image"],
                "skills": {"mode": "inline"},
            },
        )


def test_opt_in_names_validation():
    assert discover_skills(SKILLS_ROOT, names=["pick_and_place"]) == discover_skills(SKILLS_ROOT)
    assert skill_files(SKILLS_ROOT, names=["pick_and_place"]) == skill_files(SKILLS_ROOT)
    with pytest.raises(ValueError, match="no skills"):
        discover_skills(SKILLS_ROOT, names=["nonexistent_skill"])
    with pytest.raises(ValueError, match="no skills"):
        discover_skills(SKILLS_ROOT, names=["../pick_and_place"])
    with pytest.raises(ValueError, match="non-empty list"):
        discover_skills(SKILLS_ROOT, names=[])
    with pytest.raises(ValueError, match="non-empty list"):
        discover_skills(SKILLS_ROOT, names=["pick_and_place", "pick_and_place"])
    with pytest.raises(ValueError, match="non-empty list"):
        discover_skills(SKILLS_ROOT, names=123)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="non-empty list"):
        discover_skills(SKILLS_ROOT, names=[{"a": 1}])  # type: ignore[list-item]


def test_inline_skills_fenced_h2_and_identity_validation(tmp_path):
    bad_dir = tmp_path / "fenced_h2"
    bad_dir.mkdir()
    (bad_dir / "SKILL.md").write_text(
        "---\nname: fenced_h2\ndescription: Has fenced H2.\n---\n\n```python\n## comment\n```\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="raw '## '"):
        inline_skills(tmp_path, names=["fenced_h2"])
    with pytest.raises(ValueError, match="raw '## '"):
        skills_identity(tmp_path, names=["fenced_h2"], mode="inline")

    empty_dir = tmp_path / "empty_body"
    empty_dir.mkdir()
    (empty_dir / "SKILL.md").write_text(
        "---\nname: empty_body\ndescription: Empty body.\n---\n\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="non-empty"):
        skills_identity(tmp_path, names=["empty_body"], mode="inline")


def test_is_system_prompt_anchors_inline_skills_before_pick_and_supports_composed_p1():
    p1 = dt.TOOLSET_PROGRAMS_ID
    base = dt.system_prompt(p1)
    injected = base.replace(
        "\n\n## Finish",
        f"\n\n{_SKILLS_INLINE_INTRO}\n\n### evil\nsmuggled\n\n## Finish",
    )
    assert not dt.is_system_prompt(p1, injected)

    card = dt.InlineSkill(name="demo", description="d", content="Body line.")
    for composed in (
        dt.TOOLSET_PROGRAMS_VLA_ID,
        dt.TOOLSET_PROGRAMS_SINGLE_VIEW_ID,
        dt.TOOLSET_PROGRAMS_SINGLE_VIEW_VLA_ID,
    ):
        prompt = dt.system_prompt(composed, skills=[card])
        assert dt.is_system_prompt(composed, prompt)


def test_episode_workspace_shell_env_adds_skill_scripts_only_when_mounted(tmp_path):
    from types import SimpleNamespace

    from alphaapollo.tool_execution.tools.episode_workspace import PodmanEpisodeWorkspaceExecutor

    ws_off = PodmanEpisodeWorkspaceExecutor.__new__(PodmanEpisodeWorkspaceExecutor)
    ws_off._files = {"robokit/README.md": "x"}
    ws_off._robot = SimpleNamespace(container_environment={"PYTHONPATH": "/opt/robot"})
    assert ws_off._shell_environment() == {"PYTHONPATH": "/opt/robot"}

    # A skill named "scripts" with only SKILL.md must NOT false-match "/scripts/".
    ws_false = PodmanEpisodeWorkspaceExecutor.__new__(PodmanEpisodeWorkspaceExecutor)
    ws_false._files = {"skills/scripts/SKILL.md": "y"}
    ws_false._robot = SimpleNamespace(container_environment={"PYTHONPATH": "/opt/robot"})
    assert ws_false._shell_environment() == {"PYTHONPATH": "/opt/robot"}

    ws_on = PodmanEpisodeWorkspaceExecutor.__new__(PodmanEpisodeWorkspaceExecutor)
    ws_on._files = {
        "robokit/README.md": "x",
        "skills/centered_grasp/SKILL.md": "y",
        "skills/centered_grasp/scripts/grasp_geom.py": "z",
    }
    ws_on._robot = SimpleNamespace(container_environment={"PYTHONPATH": "/opt/robot"})
    assert ws_on._shell_environment() == {
        "PYTHONPATH": "/opt/robot:/workspace/skills/centered_grasp/scripts"
    }


def test_p1_default_system_prompt_sha256_matches_origin_main():
    """Guardrail: P1 system prompt & toolset_identity stay byte-identical when skills are off."""
    p1 = dt.TOOLSET_PROGRAMS_ID
    identity = dt.toolset_identity(p1)
    assert identity["toolset"] == p1
    assert identity["skills"] == []
    prompt = dt.system_prompt(p1)
    assert "## Skills" not in prompt
    # Pinned byte-exact SHA-256 of origin/main's P1 default system prompt.
    assert (
        hashlib.sha256(prompt.encode()).hexdigest()
        == "951d30538822991eda56eb9d2e2347ccb083c5b0c6fa5425a4a39b462baca3e3"
    )
    texts = {tool_id: spec.description for tool_id, spec in dt.SPECS_BY_TOOLSET[p1].items()}
    blob = json.dumps(
        {
            "tools": texts,
            "system_prompt": prompt,
            "general_tools": list(dt.GENERAL_TOOL_IDS),
            "skills": [],
        },
        sort_keys=True,
    )
    assert identity["sha256"] == hashlib.sha256(blob.encode()).hexdigest()
