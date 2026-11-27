from __future__ import annotations

from importlib import resources

import pytest
import yaml

from alphaapollo.prompts import (
    PromptConfigError,
    PromptSpec,
    load_prompt_bundle,
    prompt_digest,
    prompt_resource,
    resolve_prompt,
)

_CONSUMER_VARIABLES = (
    ("domains.robotics.vla_first", "user_template", "render_user", {"problem"}),
    ("shared.model_default", "user_template", "render_user", {"problem"}),
    ("shared.problem_analyst", "user_template", "render_user", {"problem"}),
    ("domains.math.bash.problem_analyst", "user_template", "render_user", {"problem"}),
    ("domains.math.python_code.problem_analyst", "user_template", "render_user", {"problem"}),
    ("domains.math.vanilla.proposer", "user_template", "render_user", {"problem", "candidate"}),
    ("domains.math.ensemble.proposer", "user_template", "render_user", {"problem", "candidate"}),
    ("domains.math.bash.proposer", "user_template", "render_user", {"problem", "candidate"}),
    ("domains.math.python_code.proposer", "user_template", "render_user", {"problem", "candidate"}),
    (
        "domains.math.verifier",
        "user_template",
        "render_user",
        {"request_id", "problem", "candidate"},
    ),
    (
        "domains.math.vanilla.reviser",
        "user_template",
        "render_user",
        {"problem", "candidate", "feedback"},
    ),
    (
        "domains.math.ensemble.reviser",
        "user_template",
        "render_user",
        {"problem", "candidate", "feedback"},
    ),
    (
        "domains.math.bash.reviser",
        "user_template",
        "render_user",
        {"problem", "candidate", "feedback"},
    ),
    (
        "domains.math.python_code.reviser",
        "user_template",
        "render_user",
        {"problem", "candidate", "feedback"},
    ),
    (
        "domains.math.vanilla.finalizer",
        "user_template",
        "render_user",
        {"problem", "candidate", "feedback"},
    ),
    (
        "domains.math.ensemble.finalizer",
        "user_template",
        "render_user",
        {"problem", "candidate", "feedback"},
    ),
    (
        "domains.math.bash.finalizer",
        "user_template",
        "render_user",
        {"problem", "candidate", "feedback"},
    ),
    (
        "domains.math.python_code.finalizer",
        "user_template",
        "render_user",
        {"problem", "candidate", "feedback"},
    ),
)


def test_resolver_returns_one_cached_immutable_resource() -> None:
    first = resolve_prompt("domains.math.vanilla.proposer")
    second = resolve_prompt("domains.math.vanilla.proposer")

    assert first is second
    assert first.prompt_ref == "domains.math.vanilla.proposer"
    assert first.version == 1
    assert first.variables["user_template"] == {"problem", "candidate"}

    with pytest.raises(TypeError):
        first.variables["user_template"] = frozenset()  # type: ignore[index]


def test_model_default_omits_the_system_message() -> None:
    prompt = resolve_prompt("shared.model_default")

    assert prompt.render_messages(problem="2 + 2") == ({"role": "user", "content": "2 + 2"},)
    assert prompt.digest(problem="2 + 2") == prompt_digest("", "2 + 2")


def test_prompt_spec_renders_each_declared_variant() -> None:
    prompt = PromptSpec.from_mapping(
        "custom.multimodal",
        {
            "version": 1,
            "user_template": "Observation: {observation}",
            "continuation_template": "Step {step}: {observation}",
            "visual_template": "<image>",
        },
    )

    assert prompt.render_user(observation="board") == "Observation: board"
    assert prompt.render_continuation(step=2, observation="board") == "Step 2: board"
    assert prompt.render_visual() == "<image>"


@pytest.mark.parametrize(("prompt_ref", "template", "renderer", "variables"), _CONSUMER_VARIABLES)
def test_builtin_prompt_variants_match_their_consumer_variables(
    prompt_ref: str,
    template: str,
    renderer: str,
    variables: set[str],
) -> None:
    prompt = resolve_prompt(prompt_ref)

    assert prompt.variables[template] == variables
    assert isinstance(getattr(prompt, renderer)(**dict.fromkeys(variables, "value")), str)


# The answer-format contract is what extraction reads. Adding tool text to a
# role must not reword it: an unextractable answer scores as unscoreable, not
# wrong, so a drifted sentence silently removes the run from the numerator.
_ANSWER_CONTRACT = (
    "Put the reasoning first, then give the final answer only inside "
    "<answer>...</answer>, formatted in LaTeX as \\boxed{...}. Do not put code, "
    "reasoning, or any other format inside <answer>."
)

_TOOL_VARIANTS = (
    ("problem_analyst", False),
    ("proposer", True),
    ("reviser", True),
    ("finalizer", True),
)


@pytest.mark.parametrize(("role", "answers"), _TOOL_VARIANTS)
@pytest.mark.parametrize("prefix", ["bash", "python_code"])
def test_tool_role_variants_add_tool_text_without_touching_the_contract(
    prefix: str, role: str, answers: bool
) -> None:
    """The variant differs from its vanilla twin by tool text and nothing else.

    `aime26_cli.yaml` and `aime26_tool.yaml` granted a tool that no role prompt
    mentioned, so both measured what `aime26_vanilla.yaml` measures. These
    variants say so; the vanilla resources they mirror stay untouched, which is
    what keeps the two arms comparable.
    """

    vanilla_ref = (
        "shared.problem_analyst" if role == "problem_analyst" else f"domains.math.vanilla.{role}"
    )
    vanilla = resolve_prompt(vanilla_ref)
    variant = resolve_prompt(f"domains.math.{prefix}.{role}")

    assert variant.user_template == vanilla.user_template
    assert (_ANSWER_CONTRACT in vanilla.system) is answers
    assert (_ANSWER_CONTRACT in variant.system) is answers
    if answers:
        # Last, so it is the final instruction the model reads before answering.
        assert variant.system.endswith(_ANSWER_CONTRACT)
    marker = "`bash` tool" if prefix == "bash" else "<python_code>...</python_code>"
    assert marker in variant.system
    assert marker not in vanilla.system


def test_every_packaged_prompt_has_a_consumer_variable_contract() -> None:
    def roles(directory, prefix=""):
        for resource in directory.iterdir():
            if resource.name.startswith("__"):
                continue
            name = prefix + resource.name
            if resource.is_dir():
                yield from roles(resource, name + ".")
            elif resource.name.endswith(".yaml"):
                raw = yaml.safe_load(resource.read_text(encoding="utf-8"))
                if "version" in raw:
                    yield name.removesuffix(".yaml")

    packaged = set(roles(resources.files("alphaapollo.prompts")))

    assert packaged == {case[0] for case in _CONSUMER_VARIABLES}


def test_domain_bundles_do_not_share_mutable_values() -> None:
    first = load_prompt_bundle("domains.robotics.layers")
    expected = first["skills"]["grasping.md"][0]
    first["skills"]["grasping.md"][0] = "modified by one consumer"

    second = load_prompt_bundle("domains.robotics.layers")
    assert second["skills"]["grasping.md"][0] == expected


def test_domain_bundle_does_not_relax_the_role_template_schema() -> None:
    assert load_prompt_bundle("domains.bio.ranking")["evidence_only_instruction"]
    with pytest.raises(PromptConfigError, match="unknown keys"):
        resolve_prompt("domains.bio.ranking")


def test_domain_bundles_observe_updated_packaged_instructions(tmp_path, monkeypatch) -> None:
    from alphaapollo.prompts import resolver

    resource = tmp_path / "domains" / "test" / "refresh.yaml"
    resource.parent.mkdir(parents=True)
    resource.write_text("instruction: first revision\n")
    monkeypatch.setattr(resolver.resources, "files", lambda package: tmp_path)
    assert load_prompt_bundle("domains.test.refresh") == {"instruction": "first revision"}

    resource.write_text("instruction: second revision\n")
    assert load_prompt_bundle("domains.test.refresh") == {"instruction": "second revision"}


@pytest.mark.parametrize("loader", [resolve_prompt, load_prompt_bundle, prompt_resource])
@pytest.mark.parametrize(
    "reference", ["../config", "domains..bio", "domains/bio/ranking", "shared.__init__", [], None]
)
def test_resource_loaders_reject_paths_and_malformed_references(loader, reference) -> None:
    with pytest.raises(PromptConfigError, match="dotted path"):
        loader(reference)


def test_text_resource_has_an_explicit_format_and_fails_for_missing_assets() -> None:
    resource = prompt_resource("domains.software.flashinfer_bench.official.proposer", suffix=".txt")
    assert "{definition}" in resource.read_text(encoding="utf-8")
    with pytest.raises(PromptConfigError, match="suffix"):
        prompt_resource("shared.model_default", suffix="/../../config.py")
    with pytest.raises(PromptConfigError, match="unknown prompt_ref"):
        prompt_resource("domains.bio.missing", suffix=".txt")


@pytest.mark.parametrize(
    ("stable", "canonical"),
    [
        ("roles.model_default", "shared.model_default"),
        ("roles.problem_analyst", "shared.problem_analyst"),
        ("roles.verifier", "domains.math.verifier"),
        ("roles.robotics_c2", "domains.robotics.vla_first"),
        *[
            (f"roles.{role}", f"domains.math.vanilla.{role}")
            for role in ("proposer", "reviser", "finalizer")
        ],
        *[
            (f"roles.{mode}_{role}", f"domains.math.{mode}.{role}")
            for mode in ("bash", "python_code")
            for role in ("problem_analyst", "proposer", "reviser", "finalizer")
        ],
        *[
            (f"roles.ensemble_{role}", f"domains.math.ensemble.{role}")
            for role in ("proposer", "reviser", "finalizer")
        ],
    ],
)
def test_published_role_ids_keep_their_recorded_identity(stable, canonical) -> None:
    original = resolve_prompt(stable)
    moved = resolve_prompt(canonical)
    variables = dict.fromkeys(original.variables["user_template"], "fixture")

    assert original.prompt_ref == stable
    assert original.version == moved.version
    assert original.render_messages(**variables) == moved.render_messages(**variables)
    assert original.digest(**variables) == moved.digest(**variables)
    assert str(prompt_resource(stable)) == str(prompt_resource(canonical))


@pytest.mark.parametrize(
    ("name", "content", "message"),
    [
        ("syntax", "system: [", "could not parse"),
        ("scalar", "instruction", "root must be a mapping"),
        ("sequence", "- instruction", "root must be a mapping"),
        ("keys", "42: instruction", "keys must be non-empty strings"),
    ],
)
def test_bundle_loader_reports_malformed_packaged_data(
    tmp_path, monkeypatch, name, content, message
):
    from alphaapollo.prompts import resolver

    resource = tmp_path / "domains" / "test" / f"{name}.yaml"
    resource.parent.mkdir(parents=True)
    resource.write_text(content)
    monkeypatch.setattr(resolver.resources, "files", lambda package: tmp_path)

    with pytest.raises(PromptConfigError, match=message):
        load_prompt_bundle(f"domains.test.{name}")


@pytest.mark.parametrize("changed", ["system", "with_state", "without_state"])
def test_bio_source_attestation_covers_each_rendered_template(tmp_path, monkeypatch, changed):
    from types import SimpleNamespace as NS

    from examples.bio.agent_state_comparison import agent_prompt

    names = ("system", "with_state", "without_state")
    for name in names:
        (tmp_path / f"{name}.txt").write_bytes(
            prompt_resource(f"domains.bio.agent_state.{name}", suffix=".txt").read_bytes()
        )
    monkeypatch.setattr(
        agent_prompt,
        "prompt_resource",
        lambda reference, **kwargs: tmp_path / (reference.rsplit(".", 1)[1] + ".txt"),
    )
    recipe = NS(
        tools=NS(max_attempts=8, analysis_top_n=10),
        agent=NS(max_episode_tokens=4000),
        database=NS(max_candidates=3, max_records=5, sources=["pubmed"]),
        state=NS(append_rounds=2, append_candidates=3, append_cells_per_candidate=8),
    )
    hashes = agent_prompt.prompt_source_digests()
    expected = {f"alphaapollo/prompts/domains/bio/agent_state/{name}.txt" for name in names}
    assert set(hashes) == expected
    state_enabled = changed != "without_state"
    before = agent_prompt.system_prompt(recipe, state_enabled=state_enabled)
    resource = tmp_path / f"{changed}.txt"
    resource.write_text(resource.read_text() + "PUBLIC-TEMPLATE-REVISION")
    updated = agent_prompt.prompt_source_digests()

    assert {name for name in hashes if hashes[name] != updated[name]} == {
        f"alphaapollo/prompts/domains/bio/agent_state/{changed}.txt"
    }
    assert agent_prompt.system_prompt(recipe, state_enabled=state_enabled) != before


@pytest.mark.parametrize(
    "variables, match",
    [
        ({"problem": "p"}, "missing"),
        ({"problem": "p", "candidate": "c", "extra": "x"}, "unexpected"),
    ],
)
def test_render_rejects_variable_drift(variables: dict[str, str], match: str) -> None:
    with pytest.raises(PromptConfigError, match=match):
        resolve_prompt("domains.math.vanilla.proposer").render_user(**variables)


def test_prompt_mapping_is_strict() -> None:
    with pytest.raises(PromptConfigError, match="unknown keys"):
        PromptSpec.from_mapping(
            "roles.bad", {"version": 1, "extends": "domains.math.vanilla.proposer"}
        )

    with pytest.raises(PromptConfigError, match="invalid placeholder"):
        PromptSpec.from_mapping(
            "roles.bad",
            {"version": 1, "user_template": "{problem.__class__}"},
        )


@pytest.mark.parametrize(
    "prompt_ref",
    [
        "missing.prompt",
        "roles/solver",
        "Roles.solver",
        "environments.alfworld",
        "environments.search",
        "environments.sokoban",
        [],
    ],
)
def test_resolver_rejects_unknown_or_malformed_references(prompt_ref: object) -> None:
    with pytest.raises(PromptConfigError):
        resolve_prompt(prompt_ref)  # type: ignore[arg-type]
