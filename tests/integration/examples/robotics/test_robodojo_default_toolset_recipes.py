"""RoboDojo default-toolset release recipes: base (lean images), P1 defaults, composed & general."""

from copy import deepcopy
from pathlib import Path

import pytest

from alphaapollo.domains.robotics.tools import default_toolset
from alphaapollo.workflows.config import ConfigError, compose_config_mapping
from alphaapollo.workflows.setup.robotics._methods import builder as method_builder
from alphaapollo.workflows.setup.robotics._methods import workspace as method_workspace
from alphaapollo.workflows.setup.robotics.config import parse_robotics_run_config
from alphaapollo.workflows.setup.robotics.methods import _validate_agent_method_options
from alphaapollo.workflows.setup.robotics.resources import validate_composition_config
from tests.integration.workflows.test_robodojo_evaluation import prepared as prepared

RUNS = Path("examples/robotics/configs/runs")
LEAN = "robodojo_default_toolset_base.yaml"
LEAN_GPT = "robodojo_default_toolset_base_gpt.yaml"
DEFAULT = "robodojo_default_toolset.yaml"
DEFAULT_GPT = "robodojo_default_toolset_gpt.yaml"
V1_IMAGE = "sha256:84fe93d4ba808ed65ec0fb10ce15d82c271ee2cffa87ec640009e4948901afb2"
_SESSION = "runtimes.robot_agent.options.session"
GPT_MODEL_DIFF = {
    "runtimes.robot_agent.options.model",
    f"{_SESSION}.model",
    f"{_SESSION}.provider",
    f"{_SESSION}.thinking",
    f"{_SESSION}.context_limit",
    f"{_SESSION}.sampling",
    f"{_SESSION}.audit_directory",
}
PROGRAMS_CHANGES = {
    "driver.options.toolset",
    "driver.options.workspace.robot_cli.max_actions_per_call",
}
V1_GRANT = [*default_toolset.TOOL_IDS, *default_toolset.GENERAL_TOOL_IDS]
FAKE_SKILLS = [("pick_and_place", "Pick one object and place it at a measured point.")]

_SERVICE_IDENTITY = {
    "model": "MoGe-2 ViT-L (normal)",
    "weights_sha256": "a" * 64,
    "code_sha256": "b" * 64,
}
_VLA_REPORTED = {
    "checkpoint_sha256": "a" * 64,
    "config": "pi05_base_aloha_full_sim_arx-x5_seed_0",
    "implementation": "native_harness_shared_v1",
}


def _compose_v1(monkeypatch, tmp_path, name):
    """Compose a release recipe with deterministic temporary paths."""

    audit = tmp_path / "audit"
    audit.mkdir(mode=0o700, exist_ok=True)
    package = tmp_path / "pi-coding-agent"
    package.mkdir(exist_ok=True)
    monkeypatch.setenv("ALPHAAPOLLO_PI_AUDIT_DIR", str(audit))
    monkeypatch.delenv("ALPHAAPOLLO_WORKSPACE_IMAGE", raising=False)
    monkeypatch.delenv("ALPHAAPOLLO_AGENT_MODEL", raising=False)
    monkeypatch.delenv("ALPHAAPOLLO_AGENT_EFFORT", raising=False)
    monkeypatch.delenv("ALPHAAPOLLO_PI_PROVIDER", raising=False)
    monkeypatch.setenv("ALPHAAPOLLO_WORKSPACE_NODE", "/usr/bin/node")
    monkeypatch.setenv("ALPHAAPOLLO_WORKSPACE_PI_PACKAGE", str(package))
    monkeypatch.setenv("ALPHAAPOLLO_ROBOTICS_RUN_DIR", str(tmp_path / "run"))
    monkeypatch.setenv("ALPHAAPOLLO_LOCATE_SERVICE_URL", "http://127.0.0.1:18990")
    return compose_config_mapping(RUNS / name)


def _changed(base, other, prefix=""):
    paths = set()
    for key in sorted(set(base) | set(other)):
        path = f"{prefix}{key}"
        if key not in base or key not in other:
            paths.add(path)
        elif isinstance(base[key], dict) and isinstance(other[key], dict):
            paths |= _changed(base[key], other[key], f"{path}.")
        elif base[key] != other[key]:
            paths.add(path)
    return paths


def _validate(raw):
    return _validate_agent_method_options(parse_robotics_run_config(raw))


@pytest.fixture
def integrated(monkeypatch):
    """Real workspace validation (shell, robot module) with a fixed list of skills."""

    import sys
    import types

    monkeypatch.setattr(method_workspace, "PiFileTools", lambda node, package: None)
    skills = types.ModuleType("alphaapollo.domains.robotics.skills")
    skills.discover_skills = lambda: list(FAKE_SKILLS)
    skills.skills_identity = lambda: {
        "names": [name for name, _ in FAKE_SKILLS],
        "sha256": "0" * 64,
    }
    monkeypatch.setitem(sys.modules, "alphaapollo.domains.robotics.skills", skills)


@pytest.fixture
def health_service():
    """Loopback /health endpoint; ``state["reply"]`` is what it answers."""

    import json
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    state = {"reply": {"ok": True, **_SERVICE_IDENTITY}}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            body = json.dumps(state["reply"]).encode()
            self.send_response(200 if self.path == "/health" else 404)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    state["url"] = f"http://127.0.0.1:{server.server_address[1]}"
    yield state
    server.shutdown()
    server.server_close()


def _single_view_raw(prepared, url, toolset=default_toolset.TOOLSET_PROGRAMS_SINGLE_VIEW_ID):
    raw = deepcopy(prepared.raw)
    raw["deployment"] = None
    raw["environment"]["options"]["backend"]["options"]["enable_calibration"] = True
    raw["driver"] = {
        "type": "agent",
        "options": {
            "runtime": "robot_agent",
            "toolset": toolset,
            "locate_service": url,
        },
    }
    raw["runtimes"] = {
        "robot_agent": {
            "type": "alphaapollo",
            "options": {
                "backend": {"type": "fake", "options": {}},
                "model": "fixture-model",
                "tools": list(default_toolset.TOOL_IDS),
            },
        }
    }
    return raw


def _vla_agent_raw(prepared):
    vla_grant = list(default_toolset.TOOL_IDS_BY_TOOLSET[default_toolset.TOOLSET_PROGRAMS_VLA_ID])
    raw = deepcopy(prepared.raw)
    raw["deployment"] = {
        "type": "robodojo_native",
        "options": {
            "lifecycle": "external",
            "checkpoint_sha256": "a" * 64,
            "port": 18830,
            "startup_timeout_s": 180,
            "infer_timeout_s": 300,
        },
    }
    raw["environment"]["options"]["backend"]["options"]["enable_calibration"] = True
    raw["driver"] = {
        "type": "agent",
        "options": {
            "runtime": "robot_agent",
            "toolset": default_toolset.TOOLSET_PROGRAMS_VLA_ID,
        },
    }
    raw["runtimes"] = {
        "robot_agent": {
            "type": "alphaapollo",
            "options": {
                "backend": {"type": "fake", "options": {}},
                "model": "fixture-model",
                "tools": vla_grant,
            },
        }
    }
    return raw


def test_base_recipe_is_self_contained_control_base(prepared, monkeypatch, tmp_path, integrated):
    from alphaapollo.reasoning.agents.external.agents.pi import PI_DEFAULT_COMPACTION

    raw = _compose_v1(monkeypatch, tmp_path, LEAN)
    config = parse_robotics_run_config(raw)
    validate_composition_config(config)
    runtime = raw["runtimes"]["robot_agent"]["options"]
    assert runtime["agent"] == "pi"
    assert runtime["tools"] == V1_GRANT
    assert not set(runtime["tools"]) & {"grep", "find", "ls"}
    session = runtime["session"]
    assert session["model"] == runtime["model"] == "qwen3.8-27b-fp8"
    assert session["provider"] == "harness-qwen" and session["thinking"] == "medium"
    assert session["continue_limit"] == 2
    assert (session["image_history_messages"], session["image_history_slack"]) == (2, 6)
    assert session["context_limit"] == 131072
    assert session["compaction"] == PI_DEFAULT_COMPACTION
    assert session["sampling"]["thinking_token_budget"] == 1536
    driver = raw["driver"]["options"]
    assert driver["toolset"] == default_toolset.TOOLSET_BASE_ID
    assert driver["model_image_format"] == "jpeg"
    assert "system_prompt" not in driver and "locate_service" not in driver
    workspace = driver["workspace"]
    assert workspace["image"] == V1_IMAGE
    assert workspace["file_tools"] == "pi" and workspace["timeout_s"] == 30
    assert workspace["shell"] == {"enabled": True, "timeout_s": 120}
    assert workspace["robot_cli"] == {
        "enabled": True,
        "bash_timeout_s": 600,
        "stop_after_failure": True,
        "max_actions_per_call": 16,
    }
    assert driver["tool_timeout_s"] == 120
    backend = raw["environment"]["options"]["backend"]["options"]
    assert backend["enable_calibration"] is True and not backend.get("enable_depth")
    assert raw.get("deployment") is None and raw.get("policy") is None
    assert raw["evaluation_profile"]["episode_timeout_s"] == 6000
    spec = _validate(raw)
    assert spec.toolset == default_toolset.TOOLSET_BASE_ID
    assert spec.system_prompt == default_toolset.build_base_system_prompt()
    assert default_toolset.is_system_prompt(spec.toolset, spec.system_prompt)


def test_lean_gpt_changes_only_the_model_side(prepared, monkeypatch, tmp_path, integrated):
    base = _compose_v1(monkeypatch, tmp_path, LEAN)
    raw = _compose_v1(monkeypatch, tmp_path, LEAN_GPT)
    assert _changed(base, raw) == {"execution.run_id", *GPT_MODEL_DIFF}
    session = raw["runtimes"]["robot_agent"]["options"]["session"]
    assert session["provider"] == "openai" and session["model"] == "gpt-6.1-terra"
    assert session["thinking"] == "low"
    for key in ("sampling", "context_limit", "audit_directory"):
        assert key in session and session[key] is None, key
    spec = _validate(raw)
    assert spec.toolset == default_toolset.TOOLSET_BASE_ID
    assert spec.runtime_spec.session_options["continue_limit"] == 2


@pytest.mark.parametrize(
    ("alias", "lean", "run_id"),
    [
        (DEFAULT, LEAN, "robodojo-default-toolset"),
        (DEFAULT_GPT, LEAN_GPT, "robodojo-default-toolset-gpt"),
    ],
)
def test_default_recipes_are_p1_programs_on_the_base_recipe(
    prepared, monkeypatch, tmp_path, integrated, alias, lean, run_id
):
    from alphaapollo.workflows.setup.robotics import methods

    expected = _compose_v1(monkeypatch, tmp_path, lean)
    actual = _compose_v1(monkeypatch, tmp_path, alias)
    assert _changed(expected, actual) == {"execution.run_id", *PROGRAMS_CHANGES}
    assert actual["execution"]["run_id"] == run_id
    assert actual["driver"]["options"]["toolset"] == default_toolset.DEFAULT_TOOLSET_ID
    assert default_toolset.DEFAULT_TOOLSET_ID == default_toolset.TOOLSET_PROGRAMS_ID
    spec = _validate(actual)
    assert spec.system_prompt == default_toolset.system_prompt(default_toolset.TOOLSET_PROGRAMS_ID)
    assert spec.workspace["robot_cli"] == {
        "bash_timeout_s": 600,
        "max_actions_per_call": 32,
        "stop_after_failure": True,
    }
    monkeypatch.setattr(
        method_workspace, "workspace_interface_sha256", lambda *args, **kwargs: kwargs
    )
    identity = methods._agent_method_identity(
        parse_robotics_run_config(actual),
        spec=spec,
        pi_configured_default=False,
        pi_runner_version=None,
    )
    assert identity["toolset"] == default_toolset.toolset_identity(
        default_toolset.TOOLSET_PROGRAMS_ID
    )
    assert identity["model_image_format"] == "jpeg"
    assert identity["image_history_messages"] == 2


def test_qwen_default_follows_the_gpt_default(prepared, monkeypatch, tmp_path, integrated):
    qwen = _compose_v1(monkeypatch, tmp_path, DEFAULT)
    gpt = _compose_v1(monkeypatch, tmp_path, DEFAULT_GPT)
    assert _changed(qwen, gpt) == {"execution.run_id", *GPT_MODEL_DIFF}


QWEN_FEATURE_RECIPES = (
    "robodojo_default_toolset_programs_single_view_vla",
    "robodojo_default_toolset_programs_single_view_vla_skills",
    "robodojo_default_toolset_programs_single_view_vla_skills_workflow",
)


@pytest.mark.parametrize("name", QWEN_FEATURE_RECIPES)
def test_qwen_feature_recipes_are_their_gpt_recipes_on_the_qwen_model(
    prepared, monkeypatch, tmp_path, name
):
    """The Qwen rows of results.md use the GPT feature layers with the Qwen model side."""

    monkeypatch.setattr(method_workspace, "PiFileTools", lambda node, package: None)
    monkeypatch.setenv("APOLLO_ROBODOJO_CHECKPOINT_SHA256", "d" * 64)
    qwen = _compose_v1(monkeypatch, tmp_path, f"{name}.yaml")
    gpt = _compose_v1(monkeypatch, tmp_path, f"{name}_gpt.yaml")
    assert _changed(qwen, gpt) == {"execution.run_id", *GPT_MODEL_DIFF}
    assert qwen["execution"]["run_id"] == name.replace("_", "-")
    _validate(qwen)


def test_qwen_no_vla_ablation_drops_only_the_vla(prepared, monkeypatch, tmp_path):
    monkeypatch.setattr(method_workspace, "PiFileTools", lambda node, package: None)
    monkeypatch.setenv("APOLLO_ROBODOJO_CHECKPOINT_SHA256", "d" * 64)
    prefix = "robodojo_default_toolset_programs_single_view"
    full = _compose_v1(monkeypatch, tmp_path, f"{prefix}_vla_skills_workflow.yaml")
    ablation = _compose_v1(monkeypatch, tmp_path, f"{prefix}_skills_workflow.yaml")
    assert _changed(full, ablation) == {
        "execution.run_id",
        "deployment",
        "runtimes.robot_agent.options.tools",
        "driver.options.toolset",
    }
    assert ablation["deployment"] is None
    assert "vla_act" not in ablation["runtimes"]["robot_agent"]["options"]["tools"]
    spec = _validate(ablation)
    assert spec.toolset == default_toolset.TOOLSET_PROGRAMS_SINGLE_VIEW_ID


def test_p1_recipe_is_the_gpt_default_apart_from_its_run_id(
    prepared, monkeypatch, tmp_path, integrated
):
    recipe = "robodojo_default_toolset_programs_gpt.yaml"
    if not (
        Path(__file__).resolve().parents[4] / "examples/robotics/configs/runs" / recipe
    ).is_file():
        pytest.skip("{}: {}".format(recipe, "Recipe is not part of every distribution"))
    default = _compose_v1(monkeypatch, tmp_path, DEFAULT_GPT)
    p1 = _compose_v1(monkeypatch, tmp_path, recipe)
    assert _changed(default, p1) == {"execution.run_id"}


def test_toolset_refuses_clashing_options_and_invalid_grants(
    prepared, monkeypatch, tmp_path, integrated
):
    raw = _compose_v1(monkeypatch, tmp_path, DEFAULT)
    tools = ("runtimes", "robot_agent", "options", "tools")

    def changed(path, value):
        copy = deepcopy(raw)
        node = copy
        for key in path[:-1]:
            node = node[key]
        if value is None:
            node.pop(path[-1])
        else:
            node[path[-1]] = value
        return copy

    with pytest.raises(ConfigError, match="system_prompt"):
        _validate(changed(("driver", "options", "system_prompt"), "x"))
    with pytest.raises(ConfigError, match="depth"):
        _validate(changed(("environment", "options", "backend", "options", "enable_depth"), True))
    for extra in ("ls", "grep", "find"):
        with pytest.raises(ConfigError, match=rf"does not grant \['{extra}'\]"):
            _validate(changed(tools, [*V1_GRANT, extra]))
    partial = [*default_toolset.TOOL_IDS, "read", "write"]
    with pytest.raises(ConfigError, match=r"or none of them; missing \['bash', 'edit'\]"):
        _validate(changed(tools, partial))
    with pytest.raises(ConfigError, match="only together with driver.options.workspace"):
        _validate(changed(tools, list(default_toolset.TOOL_IDS)))
    with pytest.raises(ConfigError, match="only together with driver.options.workspace"):
        _validate(changed(("driver", "options", "workspace"), None))
    for key in ("shell", "robot_cli"):
        for value in (None, {"enabled": False}):
            with pytest.raises(ConfigError, match=rf"requires driver.options.workspace.{key}"):
                _validate(changed(("driver", "options", "workspace", key), value))
    with pytest.raises(ConfigError, match="requires driver.options.workspace.robot_cli.stop"):
        _validate(
            changed(("driver", "options", "workspace", "robot_cli", "stop_after_failure"), False)
        )
    with pytest.raises(ConfigError, match="has no tools"):
        _validate(changed(tools, [*V1_GRANT, "pick_and_place"]))
    with pytest.raises(ConfigError, match="locate_service"):
        _validate(changed(("driver", "options", "locate_service"), "http://127.0.0.1:1"))
    memory = {"mode": "working", "adapter": "robotics", "profile": "full"}
    with pytest.raises(ConfigError, match="remove cross-episode memory"):
        _validate(changed(("memory",), memory))
    null_toolset = deepcopy(raw)
    null_toolset["driver"]["options"]["toolset"] = None
    with pytest.raises(ConfigError, match=r"missing required keys: \['system_prompt'\]"):
        _validate(null_toolset)


def test_a_former_toolset_id_is_refused_with_its_new_name(
    prepared, monkeypatch, tmp_path, integrated
):
    from alphaapollo.domains.robotics.tools._default_toolset.constants import (
        RENAMED_TOOLSET_IDS,
    )

    (former,) = [old for old, new in RENAMED_TOOLSET_IDS.items() if new == "robodojo_programs"]
    raw = deepcopy(_compose_v1(monkeypatch, tmp_path, DEFAULT_GPT))
    raw["driver"]["options"]["toolset"] = former
    with pytest.raises(ConfigError, match="was renamed to 'robodojo_programs'"):
        _validate(raw)


def test_model_image_format_is_a_validated_part_of_the_method(
    prepared, monkeypatch, tmp_path, integrated
):
    from alphaapollo.workflows.setup.robotics import methods

    raw = deepcopy(_compose_v1(monkeypatch, tmp_path, DEFAULT_GPT))
    raw["driver"]["options"].pop("model_image_format")
    monkeypatch.setattr(
        method_workspace, "workspace_interface_sha256", lambda *args, **kwargs: kwargs
    )
    plain = _validate(raw)
    assert plain.model_image_format is None
    lean = deepcopy(raw)
    lean["driver"]["options"]["model_image_format"] = "jpeg"
    spec = _validate(lean)
    assert spec.model_image_format == "jpeg"
    identity = methods._agent_method_identity(
        parse_robotics_run_config(lean),
        spec=spec,
        pi_configured_default=False,
        pi_runner_version=None,
    )
    assert identity["model_image_format"] == "jpeg"
    base = methods._agent_method_identity(
        parse_robotics_run_config(raw),
        spec=plain,
        pi_configured_default=False,
        pi_runner_version=None,
    )
    assert "model_image_format" not in base
    lean["driver"]["options"]["model_image_format"] = "webp"
    with pytest.raises(ConfigError, match="model_image_format must be one of"):
        _validate(lean)
    no_toolset = deepcopy(raw)
    no_toolset["driver"]["options"].pop("toolset")
    no_toolset["driver"]["options"]["system_prompt"] = "test prompt"
    no_toolset["driver"]["options"]["model_image_format"] = "jpeg"
    no_toolset["runtimes"]["robot_agent"]["options"]["tools"] = ["view_env_state"]
    with pytest.raises(ConfigError, match="model_image_format requires driver.options.toolset"):
        _validate(no_toolset)


def test_vla_free_agent_composes_without_a_policy_service(prepared, monkeypatch):
    import alphaapollo.workflows.setup.runtime as runtime_resources
    from alphaapollo.workflows.setup.robotics.resources import compose_robotics_evaluation_resources

    raw = deepcopy(prepared.raw)
    raw["deployment"] = None
    raw["environment"]["options"]["backend"]["options"]["enable_calibration"] = True
    raw["driver"] = {
        "type": "agent",
        "options": {"runtime": "robot_agent", "toolset": default_toolset.DEFAULT_TOOLSET_ID},
    }
    raw["runtimes"] = {
        "robot_agent": {
            "type": "alphaapollo",
            "options": {
                "backend": {"type": "fake", "options": {}},
                "model": "fixture-model",
                "tools": list(default_toolset.TOOL_IDS),
            },
        }
    }
    published = []
    build = runtime_resources._build_runtime

    def capture(spec, **kwargs):
        published.append(kwargs["tools"])
        return build(spec, **kwargs)

    monkeypatch.setattr(runtime_resources, "_build_runtime", capture)
    with compose_robotics_evaluation_resources(parse_robotics_run_config(raw)) as resources:
        names = [tool["function"]["name"] for tool in published[0]]
        assert names == list(default_toolset.TOOL_IDS)
        descriptions = {t["function"]["name"]: t["function"]["description"] for t in published[0]}
        assert descriptions["move"] == default_toolset.MOVE_DESCRIPTION
        assert descriptions["finish"] == default_toolset.FINISH_DESCRIPTION
        from alphaapollo.domains.robotics.policy.serving.robodojo import NoRoboDojoPolicy
        from alphaapollo.domains.robotics.runtime.backends.robodojo.session import (
            ManagedRoboDojoBackend,
        )

        backend = resources.activate_backend()
        assert isinstance(backend, ManagedRoboDojoBackend)
        assert isinstance(backend.policy, NoRoboDojoPolicy)
        assert resources.deployment_identity["type"] == "task_worker_no_policy"

    raw["runtimes"]["robot_agent"]["options"]["tools"].append("vla_act")
    with pytest.raises(ConfigError):
        validate_composition_config(parse_robotics_run_config(raw))


def test_single_view_run_records_the_service_identity_not_its_url(prepared, health_service):
    import json

    from alphaapollo.workflows.setup.robotics.resources import compose_robotics_evaluation_resources

    raw = _single_view_raw(prepared, health_service["url"])
    with compose_robotics_evaluation_resources(parse_robotics_run_config(raw)) as resources:
        identity = resources.method_identity
        assert identity["locate_service"] == _SERVICE_IDENTITY
        port = health_service["url"].rsplit(":", 1)[1]
        assert "127.0.0.1" not in json.dumps(identity) and f":{port}" not in json.dumps(identity)
    health_service["reply"] = {"ok": True, **_SERVICE_IDENTITY, "weights_sha256": "c" * 64}
    with compose_robotics_evaluation_resources(parse_robotics_run_config(raw)) as resources:
        assert resources.method_identity["locate_service"]["weights_sha256"] == "c" * 64


def test_single_view_run_does_not_start_without_a_healthy_service(prepared, health_service):
    from alphaapollo.workflows.setup.robotics.resources import compose_robotics_evaluation_resources

    health_service["reply"] = {"ok": True, "model": "MoGe-2"}
    raw = _single_view_raw(prepared, health_service["url"])
    with pytest.raises(default_toolset.SingleViewServiceError, match="weights_sha256"):
        with compose_robotics_evaluation_resources(parse_robotics_run_config(raw)):
            pass
    dead = _single_view_raw(prepared, "http://127.0.0.1:9")
    with pytest.raises(default_toolset.SingleViewServiceError, match="did not answer"):
        with compose_robotics_evaluation_resources(parse_robotics_run_config(dead)):
            pass


def test_single_view_episode_start_refuses_a_dead_or_swapped_service(health_service):
    from types import SimpleNamespace

    from alphaapollo.domains.robotics.planning.methods._agentic.session import AgentEpisode

    def episode(url):
        session = SimpleNamespace(
            _locate_service=url, _locate_service_identity=dict(_SERVICE_IDENTITY)
        )
        return SimpleNamespace(_session=session)

    AgentEpisode._check_locate_service(episode(health_service["url"]))
    AgentEpisode._check_locate_service(episode(None))
    health_service["reply"] = {"ok": True, **_SERVICE_IDENTITY, "weights_sha256": "c" * 64}
    with pytest.raises(default_toolset.SingleViewServiceError, match="this run started with"):
        AgentEpisode._check_locate_service(episode(health_service["url"]))
    with pytest.raises(default_toolset.SingleViewServiceError, match="did not answer"):
        AgentEpisode._check_locate_service(episode("http://127.0.0.1:9"))


def test_single_view_episode_evidence_carries_identity_and_faults():
    from types import SimpleNamespace

    from alphaapollo.domains.robotics.planning.methods._agentic.session import AgentEpisode

    audit = {"calls": 3, "measured": 1, "not_measured": 0, "service_faults": 2, "faults": []}
    session = SimpleNamespace(
        _locate_service="http://127.0.0.1:1", _locate_service_identity=dict(_SERVICE_IDENTITY)
    )
    episode = SimpleNamespace(_session=session, _toolset=SimpleNamespace(single_view_audit=audit))
    evidence = AgentEpisode._locate_service_evidence(episode)
    assert evidence == {"locate_service": {**_SERVICE_IDENTITY, **audit}}
    audit["calls"] = 4
    assert evidence["locate_service"]["calls"] == 3
    unbuilt = SimpleNamespace(_session=session, _toolset=None)
    assert AgentEpisode._locate_service_evidence(unbuilt) == {}
    session._locate_service_identity = None
    assert AgentEpisode._locate_service_evidence(episode) == {}


def test_single_view_session_needs_the_service_identity(prepared, health_service, monkeypatch):
    from alphaapollo.domains.robotics.planning.methods._agentic import session as session_module
    from alphaapollo.workflows.setup.robotics.resources import compose_robotics_evaluation_resources

    raw = _single_view_raw(prepared, health_service["url"])
    with compose_robotics_evaluation_resources(parse_robotics_run_config(raw)):
        pass
    create = session_module.AgentEpisodeSession.__init__

    def without_identity(self, *args, **kwargs):
        kwargs["locate_service_identity"] = None
        return create(self, *args, **kwargs)

    monkeypatch.setattr(session_module.AgentEpisodeSession, "__init__", without_identity)
    with pytest.raises(ValueError, match="identity its /health reported"):
        with compose_robotics_evaluation_resources(parse_robotics_run_config(raw)):
            pass


def test_vla_run_checks_the_shared_service_before_any_episode(prepared, monkeypatch):
    import alphaapollo.workflows.setup.runtime as runtime_resources
    from alphaapollo.domains.robotics.policy.serving import robodojo
    from alphaapollo.workflows.setup.robotics.resources import compose_robotics_evaluation_resources

    probes = []

    def probe(*, port, checkpoint_sha256):
        probes.append((port, checkpoint_sha256))
        return dict(_VLA_REPORTED)

    monkeypatch.setattr(robodojo, "shared_policy_identity", probe)
    published = []
    build = runtime_resources._build_runtime

    def capture(spec, **kwargs):
        published.append(kwargs["tools"])
        return build(spec, **kwargs)

    monkeypatch.setattr(runtime_resources, "_build_runtime", capture)
    raw = _vla_agent_raw(prepared)
    vla_grant = list(default_toolset.TOOL_IDS_BY_TOOLSET[default_toolset.TOOLSET_PROGRAMS_VLA_ID])
    with compose_robotics_evaluation_resources(parse_robotics_run_config(raw)) as resources:
        names = [tool["function"]["name"] for tool in published[0]]
        assert names == vla_grant
        descriptions = {t["function"]["name"]: t["function"]["description"] for t in published[0]}
        assert descriptions["vla_act"] == default_toolset.VLA_ACT_GATED_DESCRIPTION
        identity = resources.method_identity
        assert identity["vla_service"] == {"lifecycle": "external", **_VLA_REPORTED}
        assert identity["toolset"] == default_toolset.toolset_identity(
            default_toolset.TOOLSET_PROGRAMS_VLA_ID, general_tools=False
        )
        assert resources.deployment_identity["type"] == "task_worker_shared_policy"
    assert probes == [(18830, "a" * 64)]

    def dead(**_):
        raise robodojo.SharedPolicyServiceError("shared VLA service on port 18830 is not usable")

    monkeypatch.setattr(robodojo, "shared_policy_identity", dead)
    with pytest.raises(robodojo.SharedPolicyServiceError, match="not usable"):
        with compose_robotics_evaluation_resources(parse_robotics_run_config(raw)):
            pass


def test_session_publishes_canonical_descriptions_and_refuses_tampered_prompt(
    prepared, monkeypatch
):
    import alphaapollo.workflows.setup.runtime as runtime_resources
    from alphaapollo.domains.robotics.planning.methods._agentic import session as session_module
    from alphaapollo.workflows.setup.robotics.resources import compose_robotics_evaluation_resources

    raw = deepcopy(prepared.raw)
    raw["deployment"] = None
    raw["environment"]["options"]["backend"]["options"]["enable_calibration"] = True
    raw["driver"] = {
        "type": "agent",
        "options": {"runtime": "robot_agent", "toolset": default_toolset.DEFAULT_TOOLSET_ID},
    }
    raw["runtimes"] = {
        "robot_agent": {
            "type": "alphaapollo",
            "options": {
                "backend": {"type": "fake", "options": {}},
                "model": "fixture-model",
                "tools": list(default_toolset.TOOL_IDS),
            },
        }
    }
    published = []
    prompts = []
    build = runtime_resources._build_runtime
    create = session_module.AgentEpisodeSession.__init__

    def capture(spec, **kwargs):
        published.append(kwargs["tools"])
        return build(spec, **kwargs)

    def record(self, *args, **kwargs):
        prompts.append(kwargs["system_prompt"])
        return create(self, *args, **kwargs)

    monkeypatch.setattr(runtime_resources, "_build_runtime", capture)
    monkeypatch.setattr(session_module.AgentEpisodeSession, "__init__", record)
    with compose_robotics_evaluation_resources(parse_robotics_run_config(raw)):
        assert [tool["function"]["name"] for tool in published[0]] == list(default_toolset.TOOL_IDS)
        for tool in published[0]:
            function = tool["function"]
            spec = default_toolset.SPECS_BY_ID[function["name"]]
            assert function["description"] == spec.description
            assert function["parameters"] == spec.to_openai_tool()["function"]["parameters"]
    assert prompts == [
        default_toolset.system_prompt(default_toolset.DEFAULT_TOOLSET_ID, general_tools=False)
    ]

    def tampered(self, *args, **kwargs):
        kwargs["system_prompt"] = kwargs["system_prompt"] + "\nTask hint."
        return create(self, *args, **kwargs)

    monkeypatch.setattr(session_module.AgentEpisodeSession, "__init__", tampered)
    with pytest.raises(ValueError, match="needs a prompt from default_toolset.system_prompt"):
        with compose_robotics_evaluation_resources(parse_robotics_run_config(raw)):
            pass


def test_default_toolsets_route_pi_by_conversation_outside_the_identity(
    prepared, monkeypatch, tmp_path
):
    import alphaapollo.workflows.setup.runtime as runtime_resources
    from alphaapollo.workflows.setup.robotics import methods
    from alphaapollo.workflows.setup.robotics.resources import compose_robotics_evaluation_resources

    composed = _compose_v1(monkeypatch, tmp_path, DEFAULT)
    raw = deepcopy(prepared.raw)
    raw["deployment"] = None
    raw["environment"]["options"]["backend"]["options"]["enable_calibration"] = True
    raw["driver"] = {
        "type": "agent",
        "options": {"runtime": "robot_agent", "toolset": default_toolset.DEFAULT_TOOLSET_ID},
    }
    raw["runtimes"] = deepcopy(composed["runtimes"])
    raw["runtimes"]["robot_agent"]["options"]["tools"] = list(default_toolset.TOOL_IDS)
    built = []
    build = runtime_resources._build_runtime

    def capture(spec, **kwargs):
        built.append(spec)
        return build(spec, **kwargs)

    def identities(with_header):
        built.clear()
        monkeypatch.setattr(
            method_builder,
            "_with_conversation_header",
            methods._with_conversation_header if with_header else lambda spec, _: spec,
        )
        with compose_robotics_evaluation_resources(parse_robotics_run_config(raw)) as resources:
            [spec] = built
            return spec.session_options, resources.method_identity

    monkeypatch.setattr(runtime_resources, "_build_runtime", capture)
    routed, identity = identities(True)
    plain, baseline = identities(False)
    assert routed["conversation_header"] is True and "conversation_header" not in plain
    assert {k: v for k, v in routed.items() if k != "conversation_header"} == dict(plain)
    assert identity == baseline
    assert "conversation_header" not in repr(identity)


@pytest.mark.parametrize("recipe", [DEFAULT_GPT, DEFAULT])
@pytest.mark.parametrize("general_tools", [True, False])
def test_general_toolset_on_the_default_recipe(
    prepared, monkeypatch, tmp_path, integrated, recipe, general_tools
):
    from alphaapollo.workflows.setup.robotics import methods

    general = default_toolset.TOOLSET_GENERAL_ID
    raw = deepcopy(_compose_v1(monkeypatch, tmp_path, recipe))
    raw["driver"]["options"]["toolset"] = general
    if not general_tools:
        raw["driver"]["options"]["workspace"] = None
        raw["runtimes"]["robot_agent"]["options"]["tools"] = list(default_toolset.TOOL_IDS)
    config = parse_robotics_run_config(raw)
    validate_composition_config(config)
    spec = _validate(raw)
    assert spec.toolset == general
    assert spec.capabilities.tool_ids == default_toolset.TOOL_IDS
    assert spec.system_prompt == default_toolset.system_prompt(general, general_tools=general_tools)
    monkeypatch.setattr(
        method_workspace, "workspace_interface_sha256", lambda *args, **kwargs: kwargs
    )
    identity = methods._agent_method_identity(
        config, spec=spec, pi_configured_default=False, pi_runner_version=None
    )
    if general_tools:
        assert spec.capabilities.workspace_tool_ids == default_toolset.GENERAL_TOOL_IDS
        assert spec.workspace["robot_cli"] == {
            "bash_timeout_s": 600,
            "max_actions_per_call": 32,
            "stop_after_failure": True,
        }
    else:
        assert spec.capabilities.workspace_tool_ids == () and spec.workspace is None
        assert "workspace" not in identity
        popped = deepcopy(raw)
        popped["driver"]["options"].pop("workspace")
        popped_config = parse_robotics_run_config(popped)
        popped_spec = _validate(popped)
        assert identity == methods._agent_method_identity(
            popped_config,
            spec=popped_spec,
            pi_configured_default=False,
            pi_runner_version=None,
        )


def test_workspace_null_with_the_general_tools_is_refused(
    prepared, monkeypatch, tmp_path, integrated
):
    raw = deepcopy(_compose_v1(monkeypatch, tmp_path, DEFAULT_GPT))
    raw["driver"]["options"]["workspace"] = None
    with pytest.raises(ConfigError, match="only together with driver.options.workspace"):
        _validate(raw)


def test_general_toolset_refuses_workspace_skills(prepared, monkeypatch, tmp_path, integrated):
    import sys

    from alphaapollo.domains.robotics.planning.methods._agentic.session import AgentEpisodeSession

    general = default_toolset.TOOLSET_GENERAL_ID
    raw = deepcopy(_compose_v1(monkeypatch, tmp_path, DEFAULT_GPT))
    raw["driver"]["options"]["toolset"] = general
    raw["driver"]["options"]["workspace"]["skills"] = {"enabled": True}
    with pytest.raises(ConfigError, match="has no skills"):
        _validate(raw)
    skills_module = sys.modules["alphaapollo.domains.robotics.skills"]
    monkeypatch.setattr(skills_module, "discover_skills", lambda: [])
    with pytest.raises(ConfigError, match="has no skills"):
        _validate(raw)
    with pytest.raises(ValueError, match="has no skills"):
        AgentEpisodeSession(
            adapter=None,
            load_artifact=lambda ref: b"",
            system_prompt=default_toolset.system_prompt(general),
            prediction_horizon=50,
            replan_steps=10,
            max_vla_actions=15,
            tool_timeout_s=120,
            runtime_max_turns=None,
            quarantine=None,
            memory=None,
            tool_ids=default_toolset.TOOL_IDS,
            perception_provider=None,
            perception_capabilities=None,
            perception_provider_identity=None,
            arm_names=("left", "right"),
            toolset=general,
            workspace={"image": V1_IMAGE, "skills": True},
        )
