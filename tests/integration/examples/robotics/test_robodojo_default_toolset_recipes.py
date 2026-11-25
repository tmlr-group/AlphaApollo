"""The default-toolset recipes compose, validate and differ only in their runtime."""

from copy import deepcopy
from pathlib import Path

import pytest

from alphaapollo.domains.robotics.tools import default_toolset
from alphaapollo.workflows.config import ConfigError, compose_config_mapping
from alphaapollo.workflows.setup.robotics.config import parse_robotics_run_config
from alphaapollo.workflows.setup.robotics.methods import _validate_agent_method_options
from alphaapollo.workflows.setup.robotics.resources import validate_composition_config
from tests.integration.workflows.test_robodojo_evaluation import prepared as prepared

RUNS = Path("examples/robotics/configs/runs")
NAMES = ("robodojo_default_toolset_v0.yaml", "robodojo_default_toolset_v0_gpt.yaml")
AGY = "robodojo_default_toolset_v0_agy.yaml"


def _compose(monkeypatch, tmp_path, name):
    audit = tmp_path / "audit"
    audit.mkdir(mode=0o700, exist_ok=True)
    monkeypatch.setenv("ALPHAAPOLLO_PI_AUDIT_DIR", str(audit))
    raw = compose_config_mapping(RUNS / name)
    config = parse_robotics_run_config(raw)
    validate_composition_config(config)
    return raw, config


@pytest.mark.parametrize("name", (*NAMES, AGY))
def test_recipe_grants_the_seven_tools_and_owned_prompt(prepared, monkeypatch, tmp_path, name):
    raw, config = _compose(monkeypatch, tmp_path, name)
    assert raw["runtimes"]["robot_agent"]["options"]["tools"] == list(default_toolset.TOOL_IDS)
    assert "system_prompt" not in raw["driver"]["options"]
    assert raw["environment"]["options"]["backend"]["options"]["enable_calibration"] is True
    assert not raw["environment"]["options"]["backend"]["options"].get("enable_depth")
    assert raw.get("deployment") is None and raw.get("policy") is None
    assert raw["evaluation_profile"]["episode_timeout_s"] == 6000
    spec = _validate_agent_method_options(config)
    assert spec.toolset == default_toolset.TOOLSET_ID
    assert spec.system_prompt == default_toolset.SYSTEM_PROMPT
    assert spec.capabilities.tool_ids == default_toolset.TOOL_IDS


def test_gpt_and_qwen_recipes_differ_only_in_runtime(prepared, monkeypatch, tmp_path):
    qwen, gpt = (deepcopy(_compose(monkeypatch, tmp_path, name)[0]) for name in NAMES)
    for raw in (qwen, gpt):
        raw["execution"].pop("run_id")
        raw["runtimes"].pop("robot_agent")
    assert qwen == gpt


def test_agy_recipe_differs_from_qwen_only_in_runtime(prepared, monkeypatch, tmp_path):
    qwen, agy = (deepcopy(_compose(monkeypatch, tmp_path, name)[0]) for name in (NAMES[0], AGY))
    options = agy["runtimes"]["robot_agent"]["options"]
    assert options["agent"] == "agy"
    assert options["tools"] == list(default_toolset.TOOL_IDS)
    assert options["session"]["proxy"] is None
    assert options["session"]["memory_max"] == "3G"
    for raw in (qwen, agy):
        raw["execution"].pop("run_id")
        raw["runtimes"].pop("robot_agent")
    assert qwen == agy


def test_toolset_refuses_a_second_prompt_and_simulator_depth(prepared, monkeypatch, tmp_path):
    raw, _ = _compose(monkeypatch, tmp_path, NAMES[0])
    with_prompt = deepcopy(raw)
    with_prompt["driver"]["options"]["system_prompt"] = "x"
    with pytest.raises(ConfigError, match="system_prompt"):
        _validate_agent_method_options(parse_robotics_run_config(with_prompt))
    with_depth = deepcopy(raw)
    with_depth["environment"]["options"]["backend"]["options"]["enable_depth"] = True
    with pytest.raises(ConfigError, match="depth"):
        _validate_agent_method_options(parse_robotics_run_config(with_depth))


def test_toolset_refuses_cross_episode_memory(prepared, monkeypatch, tmp_path):
    raw, _ = _compose(monkeypatch, tmp_path, NAMES[0])
    raw = deepcopy(raw)
    raw["memory"] = {"mode": "working", "adapter": "robotics", "profile": "full"}
    with pytest.raises(ConfigError, match="remove cross-episode memory"):
        _validate_agent_method_options(parse_robotics_run_config(raw))


def test_a_null_toolset_still_requires_a_system_prompt(prepared, monkeypatch, tmp_path):
    raw, _ = _compose(monkeypatch, tmp_path, NAMES[0])
    raw = deepcopy(raw)
    raw["driver"]["options"]["toolset"] = None
    with pytest.raises(ConfigError, match=r"missing required keys: \['system_prompt'\]"):
        _validate_agent_method_options(parse_robotics_run_config(raw))


def test_vla_free_agent_composes_without_a_policy_service(prepared, monkeypatch):
    import alphaapollo.workflows.setup.runtime as runtime_resources
    from alphaapollo.workflows.setup.robotics.resources import compose_robotics_evaluation_resources

    raw = deepcopy(prepared.raw)
    raw["deployment"] = None
    raw["environment"]["options"]["backend"]["options"]["enable_calibration"] = True
    raw["driver"] = {
        "type": "agent",
        "options": {"runtime": "robot_agent", "toolset": default_toolset.TOOLSET_ID},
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


@pytest.mark.parametrize(
    "name",
    (
        "robodojo_default_toolset_v0_single_view.yaml",
        "robodojo_default_toolset_v0_single_view_gpt.yaml",
    ),
)
def test_single_view_ablation_adds_only_the_locate_service(prepared, monkeypatch, tmp_path, name):
    monkeypatch.setenv("ALPHAAPOLLO_LOCATE_SERVICE_URL", "http://127.0.0.1:18990")
    raw, config = _compose(monkeypatch, tmp_path, name)
    base, _ = _compose(monkeypatch, tmp_path, name.replace("_single_view", ""))
    assert not raw["environment"]["options"]["backend"]["options"].get("enable_depth")
    spec = _validate_agent_method_options(config)
    assert spec.toolset == default_toolset.TOOLSET_SINGLE_VIEW_ID
    assert spec.locate_service == "http://127.0.0.1:18990"
    assert spec.system_prompt == default_toolset.SYSTEM_PROMPT
    locate = default_toolset.SPECS_BY_TOOLSET[spec.toolset]["locate"]
    assert locate.parameters["properties"]["points"]["minItems"] == 1
    trimmed = [deepcopy(x) for x in (raw, base)]
    for side in trimmed:
        side["execution"].pop("run_id")
        side["driver"]["options"].pop("locate_service", None)
        side["driver"]["options"].pop("toolset")
    assert trimmed[0] == trimmed[1]
    missing = deepcopy(raw)
    missing["driver"]["options"].pop("locate_service")
    with pytest.raises(ConfigError, match="locate_service"):
        _validate_agent_method_options(parse_robotics_run_config(missing))
    extra = deepcopy(base)
    extra["driver"]["options"]["locate_service"] = "http://127.0.0.1:1"
    with pytest.raises(ConfigError, match="locate_service"):
        _validate_agent_method_options(parse_robotics_run_config(extra))
    # The variant is about locate: without it the run would be the base toolset under
    # the single-view identity.
    unlocated = deepcopy(raw)
    unlocated["runtimes"]["robot_agent"]["options"]["tools"].remove("locate")
    with pytest.raises(ConfigError, match="needs the tools \\['locate'\\]"):
        _validate_agent_method_options(parse_robotics_run_config(unlocated))


_SERVICE_IDENTITY = {
    "model": "MoGe-2 ViT-L (normal)",
    "weights_sha256": "a" * 64,
    "code_sha256": "b" * 64,
}


@pytest.fixture
def health_service():
    """A loopback /health endpoint; ``state["reply"]`` is what it answers."""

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


def _single_view_raw(prepared, url, toolset=default_toolset.TOOLSET_V1_SINGLE_VIEW_ID):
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


def test_single_view_run_records_the_service_identity_not_its_url(prepared, health_service):
    import json

    from alphaapollo.workflows.setup.robotics.resources import compose_robotics_evaluation_resources

    raw = _single_view_raw(prepared, health_service["url"])
    with compose_robotics_evaluation_resources(parse_robotics_run_config(raw)) as resources:
        identity = resources.method_identity
        assert identity["locate_service"] == _SERVICE_IDENTITY
        port = health_service["url"].rsplit(":", 1)[1]
        assert "127.0.0.1" not in json.dumps(identity) and f":{port}" not in json.dumps(identity)
    # Other weights are another method.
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
    audit["calls"] = 4  # a copy: later calls do not rewrite delivered evidence
    assert evidence["locate_service"]["calls"] == 3
    # Without a service, or before the toolset exists, there is nothing to add.
    unbuilt = SimpleNamespace(_session=session, _toolset=None)
    assert AgentEpisode._locate_service_evidence(unbuilt) == {}
    # v0 single view has a service but no checked identity: nothing either.
    session._locate_service_identity = None
    assert AgentEpisode._locate_service_evidence(episode) == {}


def test_v0_single_view_neither_probes_nor_records_its_service(prepared, monkeypatch):
    """v0 single view is unchanged: no /health at run or episode start, no identity."""

    from types import SimpleNamespace

    from alphaapollo.domains.robotics.planning.methods._agentic import session as session_module
    from alphaapollo.domains.robotics.planning.methods._agentic.session import AgentEpisode
    from alphaapollo.workflows.setup.robotics.resources import compose_robotics_evaluation_resources

    def no_health(self, **kwargs):
        raise AssertionError("v0 single view must not probe /health")

    monkeypatch.setattr(default_toolset.SingleViewClient, "health", no_health)
    sessions = []
    create = session_module.AgentEpisodeSession.__init__

    def record(self, *args, **kwargs):
        sessions.append(self)
        return create(self, *args, **kwargs)

    monkeypatch.setattr(session_module.AgentEpisodeSession, "__init__", record)
    raw = _single_view_raw(prepared, "http://127.0.0.1:9", default_toolset.TOOLSET_SINGLE_VIEW_ID)
    with compose_robotics_evaluation_resources(parse_robotics_run_config(raw)) as resources:
        assert "locate_service" not in resources.method_identity
    ((session),) = sessions
    assert session._locate_service == "http://127.0.0.1:9"
    assert session._locate_service_identity is None
    AgentEpisode._check_locate_service(SimpleNamespace(_session=session))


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


@pytest.mark.parametrize(
    "name",
    (
        "robodojo_default_toolset_v0_pick_place.yaml",
        "robodojo_default_toolset_v0_pick_place_gpt.yaml",
    ),
)
def test_pick_place_ablation_adds_one_tool_and_one_prompt_line(
    prepared, monkeypatch, tmp_path, name
):
    raw, config = _compose(monkeypatch, tmp_path, name)
    base, _ = _compose(monkeypatch, tmp_path, name.replace("_pick_place", ""))
    spec = _validate_agent_method_options(config)
    assert spec.toolset == default_toolset.TOOLSET_PICK_PLACE_ID
    assert "pick_and_place" in spec.capabilities.tool_ids
    assert spec.system_prompt != default_toolset.SYSTEM_PROMPT
    assert (
        spec.system_prompt.replace(
            "pick_and_place runs steps 1 to 6 in one call for an ordinary pick-and-place; use\n"
            "move, grasp and release yourself when it fails or the motion is different.\n",
            "",
        )
        == default_toolset.SYSTEM_PROMPT
    )
    trimmed = [deepcopy(x) for x in (raw, base)]
    for side in trimmed:
        side["execution"].pop("run_id")
        side["driver"]["options"].pop("toolset")
        side["runtimes"]["robot_agent"]["options"].pop("tools")
    assert trimmed[0] == trimmed[1]
    # The added prompt line names pick_and_place, so the grant must contain it.
    ungranted = deepcopy(raw)
    ungranted["runtimes"]["robot_agent"]["options"]["tools"].remove("pick_and_place")
    with pytest.raises(ConfigError, match="needs the tools \\['pick_and_place'\\]"):
        _validate_agent_method_options(parse_robotics_run_config(ungranted))


def test_workspace_ablation_adds_only_the_workspace(prepared, monkeypatch, tmp_path):
    from alphaapollo.workflows.setup.robotics import methods

    # The Pi package itself is checked on the host that runs the episodes.
    monkeypatch.setattr(methods, "PiFileTools", lambda node, package: None)
    package = tmp_path / "pi-coding-agent"
    package.mkdir()
    monkeypatch.setenv("ALPHAAPOLLO_WORKSPACE_IMAGE", "sha256:" + "a" * 64)
    monkeypatch.setenv("ALPHAAPOLLO_WORKSPACE_NODE", "/usr/bin/node")
    monkeypatch.setenv("ALPHAAPOLLO_WORKSPACE_PI_PACKAGE", str(package))
    monkeypatch.setenv("ALPHAAPOLLO_ROBOTICS_RUN_DIR", str(tmp_path / "run"))
    raw, config = _compose(monkeypatch, tmp_path, "robodojo_default_toolset_v0_workspace.yaml")
    base, _ = _compose(monkeypatch, tmp_path, "robodojo_default_toolset_v0.yaml")
    spec = _validate_agent_method_options(config)
    assert spec.toolset == default_toolset.TOOLSET_ID
    assert spec.system_prompt == default_toolset.SYSTEM_PROMPT
    assert spec.capabilities.tool_ids == default_toolset.TOOL_IDS
    assert spec.capabilities.workspace_tool_ids == ("read", "ls", "grep", "find", "write")
    workspace = raw["driver"]["options"]["workspace"]
    assert workspace["file_tools"] == "pi"
    # The largest allowed limit: a slow container start must not cost the episode.
    assert workspace["timeout_s"] == 30
    assert all(workspace["memory_aids"].values()) and len(workspace["memory_aids"]) == 4
    trimmed = [deepcopy(x) for x in (raw, base)]
    for side in trimmed:
        side["execution"].pop("run_id")
        side["driver"]["options"].pop("workspace", None)
        side["runtimes"]["robot_agent"]["options"].pop("tools")
    assert trimmed[0] == trimmed[1]


# ---------------------------------------------------------------------------
# robodojo_default_v1 recipes
# ---------------------------------------------------------------------------
# Three groups of tests:
# * composition and the toolset's own rules run on any build;
# * `integrated` uses the real workspace validation (shell, robot module, skills) with
#   a fixed list of skills, so the toolset's side of the v1 method (grant, prompt,
#   identity inputs) does not depend on which skills the package ships;
# * `test_v1_recipe_validates_end_to_end` uses the real skills too, and is skipped
#   only on a build that lacks what the recipe needs (see _needs).

V1 = "robodojo_default_toolset_v1.yaml"
V1_IMAGE = "sha256:84fe93d4ba808ed65ec0fb10ce15d82c271ee2cffa87ec640009e4948901afb2"
_SESSION = "runtimes.robot_agent.options.session"
# Every key a variant changes relative to robodojo_default_toolset_v1.yaml.
V1_VARIANTS = {
    "robodojo_default_toolset_v1_images2.yaml": {f"{_SESSION}.image_history_messages"},
    "robodojo_default_toolset_v1_single_view.yaml": {
        "driver.options.toolset",
        "driver.options.locate_service",
    },
    "robodojo_default_toolset_v1_skills.yaml": {"driver.options.workspace.skills"},
    "robodojo_default_toolset_v1_single_view_skills.yaml": {
        "driver.options.toolset",
        "driver.options.locate_service",
        "driver.options.workspace.skills",
    },
    "robodojo_default_toolset_v1_think_low.yaml": {f"{_SESSION}.thinking"},
    "robodojo_default_toolset_v1_gpt.yaml": {
        "runtimes.robot_agent.options.model",
        f"{_SESSION}.model",
        f"{_SESSION}.provider",
        f"{_SESSION}.thinking",
        f"{_SESSION}.context_limit",
        f"{_SESSION}.sampling",
        f"{_SESSION}.audit_directory",
    },
}
V1_NAMES = (V1, *V1_VARIANTS)
V1_GRANT = [*default_toolset.TOOL_IDS, *default_toolset.GENERAL_TOOL_IDS]
FAKE_SKILLS = [("pick_and_place", "Pick one object and place it at a measured point.")]


def _compose_v1(monkeypatch, tmp_path, name):
    """Compose and parse only: method validation is what the tests below examine."""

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


def _needs(*keys):
    """Skip reason, or None, for what the real workspace of this build still lacks.

    bash and edit come with driver.options.workspace.shell; robot_cli and skills are
    further keys of driver.options.workspace.
    """

    import inspect

    from alphaapollo.tool_execution.tools.episode_workspace import WORKSPACE_TOOL_IDS
    from alphaapollo.workflows.setup.robotics import methods

    source = inspect.getsource(methods._workspace_options)
    missing = [key for key in keys if f'"{key}"' not in source]
    if not {"bash", "edit"} <= set(WORKSPACE_TOOL_IDS):
        missing.insert(0, "the workspace tools bash and edit")
    return f"this build's episode workspace lacks {missing}" if missing else None


@pytest.fixture
def integrated(monkeypatch):
    """The real workspace side of v1 (shell, robot module) with a fixed list of skills."""

    import sys
    import types

    from alphaapollo.workflows.setup.robotics import methods

    # The real workspace validation; the Pi package itself is checked on the run host.
    monkeypatch.setattr(methods, "PiFileTools", lambda node, package: None)
    skills = types.ModuleType("alphaapollo.domains.robotics.skills")
    skills.discover_skills = lambda: list(FAKE_SKILLS)
    skills.skills_identity = lambda: {
        "names": [name for name, _ in FAKE_SKILLS],
        "sha256": "0" * 64,
    }
    monkeypatch.setitem(sys.modules, "alphaapollo.domains.robotics.skills", skills)


def test_v1_recipe_is_the_default_system(prepared, monkeypatch, tmp_path):
    raw = _compose_v1(monkeypatch, tmp_path, V1)
    runtime = raw["runtimes"]["robot_agent"]["options"]
    assert runtime["agent"] == "pi"
    assert runtime["tools"] == V1_GRANT
    assert not set(runtime["tools"]) & {"grep", "find", "ls"}
    session = runtime["session"]
    assert session["model"] == runtime["model"] == "qwen3.8-27b-fp8"
    assert session["provider"] == "harness-qwen" and session["thinking"] == "medium"
    # Every image stays in the context: the window is not configured at all.
    assert "image_history_messages" not in session
    assert session["context_limit"] == 131072
    from alphaapollo.reasoning.agents.external.agents.pi import PI_DEFAULT_COMPACTION

    assert session["compaction"] == PI_DEFAULT_COMPACTION
    assert session["compaction"] == {
        "enabled": True,
        "reserveTokens": 16384,
        "keepRecentTokens": 20000,
    }
    driver = raw["driver"]["options"]
    assert driver["toolset"] == default_toolset.TOOLSET_V1_ID
    assert "system_prompt" not in driver and "locate_service" not in driver
    workspace = driver["workspace"]
    assert workspace["image"] == V1_IMAGE
    assert workspace["file_tools"] == "pi" and workspace["timeout_s"] == 30
    assert workspace["shell"] == {"enabled": True, "timeout_s": 120}
    assert workspace["robot_cli"] == {"enabled": True, "bash_timeout_s": 600}
    # A robot action has its own bound; programs act while one is left of the 600 s.
    assert driver["tool_timeout_s"] == 120
    assert "skills" not in workspace and "memory_aids" not in workspace
    backend = raw["environment"]["options"]["backend"]["options"]
    assert backend["enable_calibration"] is True and not backend.get("enable_depth")
    assert raw.get("deployment") is None and raw.get("policy") is None
    assert raw["evaluation_profile"]["episode_timeout_s"] == 6000
    # The benchmark side is the one v0 was measured on.
    v0 = _compose(monkeypatch, tmp_path, NAMES[0])[0]
    for key in ("dataset", "evaluation_profile", "environment", "output"):
        assert raw[key] == v0[key], key
    assert _changed(v0["execution"], raw["execution"]) == {"run_id"}


@pytest.mark.parametrize("name", V1_VARIANTS)
def test_v1_variant_changes_only_what_it_names(prepared, monkeypatch, tmp_path, name):
    base = _compose_v1(monkeypatch, tmp_path, V1)
    raw = _compose_v1(monkeypatch, tmp_path, name)
    assert _changed(base, raw) == {"execution.run_id", *V1_VARIANTS[name]}
    session = raw["runtimes"]["robot_agent"]["options"]["session"]
    driver = raw["driver"]["options"]
    assert "system_prompt" not in driver
    assert raw["runtimes"]["robot_agent"]["options"]["tools"] == V1_GRANT
    if "images2" in name:
        assert session["image_history_messages"] == 2
    else:
        assert "image_history_messages" not in session
    single_view = "single_view" in name
    assert driver["toolset"] == (
        default_toolset.TOOLSET_V1_SINGLE_VIEW_ID if single_view else default_toolset.TOOLSET_V1_ID
    )
    assert driver.get("locate_service") == ("http://127.0.0.1:18990" if single_view else None)
    assert driver["workspace"].get("skills") == ({"enabled": True} if "skills" in name else None)
    assert session["thinking"] == ("medium" if "gpt" not in name and "low" not in name else "low")
    if "gpt" in name:
        assert session["provider"] == "openai" and session["model"] == "gpt-6.1-terra"
        # Required with Pi's official OpenAI login: its extension refuses them otherwise.
        for key in ("sampling", "context_limit", "audit_directory"):
            assert key in session and session[key] is None, key
        assert session["compaction"]["enabled"] is True
    else:
        assert session["provider"] == "harness-qwen" and session["context_limit"] == 131072


@pytest.mark.parametrize("name", V1_NAMES)
def test_v1_recipe_names_the_tools_a_build_without_the_shell_lacks(
    prepared, monkeypatch, tmp_path, name
):
    if _needs() is None:
        pytest.skip("this build's episode workspace serves bash and edit")
    raw = _compose_v1(monkeypatch, tmp_path, name)
    with pytest.raises(ConfigError, match=r"needs the workspace tools \['bash', 'edit'\]"):
        _validate(raw)


@pytest.mark.parametrize("name", V1_NAMES)
def test_v1_recipe_method_follows_the_grant(prepared, monkeypatch, tmp_path, integrated, name):
    raw = _compose_v1(monkeypatch, tmp_path, name)
    spec = _validate(raw)
    single_view = "single_view" in name
    assert spec.toolset == (
        default_toolset.TOOLSET_V1_SINGLE_VIEW_ID if single_view else default_toolset.TOOLSET_V1_ID
    )
    assert spec.capabilities.tool_ids == default_toolset.TOOL_IDS
    assert spec.capabilities.workspace_tool_ids == default_toolset.GENERAL_TOOL_IDS
    assert spec.capabilities.runtime_tool_ids == tuple(V1_GRANT)
    skills = tuple(FAKE_SKILLS) if "skills" in name else None
    assert spec.toolset_skills == skills
    assert spec.system_prompt == default_toolset.build_system_prompt(skills)
    assert ("## Skills" in spec.system_prompt) == ("skills" in name)
    assert "## Workspace and programs" in spec.system_prompt
    assert default_toolset.is_system_prompt(spec.toolset, spec.system_prompt)
    # Not the configured-default Pi route, whose image window stays fixed at 2.
    assert spec.pi_configured_default is False
    session = spec.runtime_spec.session_options
    assert session.get("image_history_messages") == (2 if "images2" in name else None)
    assert session.get("context_limit") == (None if "gpt" in name else 131072)
    assert session["thinking"] == ("medium" if "gpt" not in name and "low" not in name else "low")
    locate = default_toolset.SPECS_BY_TOOLSET[spec.toolset]["locate"]
    assert locate.parameters["properties"]["points"]["minItems"] == (1 if single_view else 2)


def test_v1_refuses_grants_and_prompts_the_toolset_does_not_own(
    prepared, monkeypatch, tmp_path, integrated
):
    raw = _compose_v1(monkeypatch, tmp_path, V1)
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
    # The prompt tells the model to run programs that import the robot module.
    for key in ("shell", "robot_cli"):
        for value in (None, {"enabled": False}):
            with pytest.raises(ConfigError, match=rf"requires driver.options.workspace.{key}"):
                _validate(changed(("driver", "options", "workspace", key), value))
    with pytest.raises(ConfigError, match="has no tools"):
        _validate(changed(tools, [*V1_GRANT, "pick_and_place"]))
    without_locate = deepcopy(raw)
    without_locate["driver"]["options"].update(
        toolset=default_toolset.TOOLSET_V1_SINGLE_VIEW_ID, locate_service="http://127.0.0.1:1"
    )
    without_locate["runtimes"]["robot_agent"]["options"]["tools"].remove("locate")
    with pytest.raises(ConfigError, match="needs the tools \\['locate'\\]"):
        _validate(without_locate)
    with pytest.raises(ConfigError, match="locate_service"):
        _validate(changed(("driver", "options", "locate_service"), "http://127.0.0.1:1"))
    memory = {"mode": "working", "adapter": "robotics", "profile": "full"}
    with pytest.raises(ConfigError, match="remove cross-episode memory"):
        _validate(changed(("memory",), memory))
    # v0 has no skills section to list them in.
    v0 = changed(("driver", "options", "workspace", "skills"), {"enabled": True})
    v0["driver"]["options"]["toolset"] = default_toolset.TOOLSET_ID
    v0["runtimes"]["robot_agent"]["options"]["tools"] = [*default_toolset.TOOL_IDS, "read", "bash"]
    with pytest.raises(ConfigError, match="has no skills"):
        _validate(v0)


@pytest.mark.parametrize("images", (None, 2))
def test_v1_robot_tools_only_is_a_valid_ablation_on_any_build(
    prepared, monkeypatch, tmp_path, images
):
    """Without the general tools: no workspace, no workspace section, another identity."""

    from alphaapollo.workflows.setup.robotics.methods import _agent_method_identity

    raw = deepcopy(_compose_v1(monkeypatch, tmp_path, V1))
    raw["driver"]["options"].pop("workspace")
    raw["runtimes"]["robot_agent"]["options"]["tools"] = list(default_toolset.TOOL_IDS)
    if images is not None:
        raw["runtimes"]["robot_agent"]["options"]["session"]["image_history_messages"] = images
    config = parse_robotics_run_config(raw)
    validate_composition_config(config)
    spec = _validate_agent_method_options(config)
    assert spec.toolset == default_toolset.TOOLSET_V1_ID
    assert spec.capabilities.tool_ids == default_toolset.TOOL_IDS
    assert spec.capabilities.workspace_tool_ids == () and spec.workspace is None
    assert spec.system_prompt == default_toolset.build_system_prompt(general_tools=False)
    assert "## Workspace and programs" not in spec.system_prompt
    identity = _agent_method_identity(
        config, spec=spec, pi_configured_default=False, pi_runner_version=None
    )
    assert identity["toolset"] == default_toolset.toolset_identity(
        default_toolset.TOOLSET_V1_ID, general_tools=False
    )
    assert identity["toolset"] != default_toolset.toolset_identity(default_toolset.TOOLSET_V1_ID)
    assert identity["toolset"]["general_tools"] == []
    assert identity["image_history_messages"] == images
    assert "workspace" not in identity
    import hashlib

    assert identity["system_prompt_digest"] == (
        hashlib.sha256(spec.system_prompt.encode()).hexdigest()
    )


def test_v1_identity_names_the_general_tools_and_skills(
    prepared, monkeypatch, tmp_path, integrated
):
    from alphaapollo.workflows.setup.robotics import methods

    # The workspace's own identity (image, tool specs, README) is not the toolset's.
    monkeypatch.setattr(methods, "workspace_interface_sha256", lambda *args, **kwargs: "0" * 64)
    identities = {}
    for name in (V1, "robodojo_default_toolset_v1_skills.yaml"):
        config = parse_robotics_run_config(_compose_v1(monkeypatch, tmp_path, name))
        spec = _validate_agent_method_options(config)
        identities[name] = methods._agent_method_identity(
            config, spec=spec, pi_configured_default=False, pi_runner_version=None
        )["toolset"]
    assert identities[V1] == default_toolset.toolset_identity(default_toolset.TOOLSET_V1_ID)
    assert identities[V1]["general_tools"] == list(default_toolset.GENERAL_TOOL_IDS)
    with_skills = identities["robodojo_default_toolset_v1_skills.yaml"]
    assert with_skills == default_toolset.toolset_identity(
        default_toolset.TOOLSET_V1_ID, skills=FAKE_SKILLS
    )
    assert with_skills["skills"] == ["pick_and_place"]
    assert with_skills["sha256"] != identities[V1]["sha256"]


def test_v1_session_publishes_the_v1_descriptions_and_refuses_another_prompt(prepared, monkeypatch):
    import alphaapollo.workflows.setup.runtime as runtime_resources
    from alphaapollo.domains.robotics.planning.methods._agentic import session as session_module
    from alphaapollo.workflows.setup.robotics.resources import compose_robotics_evaluation_resources

    raw = deepcopy(prepared.raw)
    raw["deployment"] = None
    raw["environment"]["options"]["backend"]["options"]["enable_calibration"] = True
    raw["driver"] = {
        "type": "agent",
        "options": {"runtime": "robot_agent", "toolset": default_toolset.TOOLSET_V1_ID},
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
            assert function["description"] == default_toolset.V1_DESCRIPTIONS[function["name"]]
            v0 = default_toolset.SPECS_BY_ID[function["name"]].to_openai_tool()["function"]
            assert function["parameters"] == v0["parameters"]
    assert prompts == [default_toolset.build_system_prompt(general_tools=False)]

    # A session built with any other text under the v1 toolset is refused.
    def tampered(self, *args, **kwargs):
        kwargs["system_prompt"] = kwargs["system_prompt"] + "\nTask hint."
        return create(self, *args, **kwargs)

    monkeypatch.setattr(session_module.AgentEpisodeSession, "__init__", tampered)
    with pytest.raises(ValueError, match="needs a prompt from default_toolset.system_prompt"):
        with compose_robotics_evaluation_resources(parse_robotics_run_config(raw)):
            pass


# What each recipe needs from the episode workspace before it validates for real:
# every one needs the container shell (bash, edit; workspace.shell) and the robot
# module (workspace.robot_cli); the two skills recipes also need workspace.skills.
@pytest.mark.parametrize("name", V1_NAMES)
def test_v1_recipe_validates_end_to_end(prepared, monkeypatch, tmp_path, name):
    lacking = _needs("shell", "robot_cli", *(("skills",) if "skills" in name else ()))
    if lacking:
        pytest.skip(lacking)
    from alphaapollo.workflows.setup.robotics import methods

    # The Pi package itself is checked on the host that runs the episodes.
    monkeypatch.setattr(methods, "PiFileTools", lambda node, package: None)
    config = parse_robotics_run_config(_compose_v1(monkeypatch, tmp_path, name))
    validate_composition_config(config)
    spec = _validate_agent_method_options(config)
    assert spec.toolset in default_toolset.V1_TOOLSET_IDS
    assert spec.capabilities.workspace_tool_ids == default_toolset.GENERAL_TOOL_IDS
    assert spec.workspace["image"] == V1_IMAGE
    assert default_toolset.is_system_prompt(spec.toolset, spec.system_prompt)
    assert ("## Skills" in spec.system_prompt) == ("skills" in name)


@pytest.mark.parametrize("toolset", (default_toolset.TOOLSET_ID, default_toolset.TOOLSET_V1_ID))
def test_default_toolsets_route_pi_by_conversation_outside_the_identity(
    prepared, monkeypatch, tmp_path, toolset
):
    """v0/v0.1 and v1 Pi sessions send X-Conversation-ID; no identity changes."""

    import alphaapollo.workflows.setup.runtime as runtime_resources
    from alphaapollo.workflows.setup.robotics import methods
    from alphaapollo.workflows.setup.robotics.resources import compose_robotics_evaluation_resources

    composed, _ = _compose(monkeypatch, tmp_path, NAMES[0])
    raw = deepcopy(prepared.raw)
    raw["deployment"] = None
    raw["environment"]["options"]["backend"]["options"]["enable_calibration"] = True
    raw["driver"] = {"type": "agent", "options": {"runtime": "robot_agent", "toolset": toolset}}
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
            methods,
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
