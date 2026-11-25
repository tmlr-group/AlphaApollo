import json
import re
import shutil
import subprocess

import pytest
import yaml

from examples.bio.config import load_gene_discovery_run_config
from examples.bio.frozen_ranking.config import load_config as load_ranking_config
from examples.bio.pi_profile import load_pi_profile
from examples.bio.run_agent_only import AgentOnlyConfig
from examples.bio.workflow_settings import catalog as settings_catalog
from examples.bio.workflow_settings.catalog import build_catalog
from examples.bio.workflow_settings.page import STATIC, render_page


def test_catalog_round_trips_through_current_launchers(tmp_path, monkeypatch):
    for name in ("BIO_STATE_MODEL_DIR", "BIO_STATE_MODEL_BINDING", "BIO_PERTURBHD_PARQUET"):
        monkeypatch.setenv(name, f"/fixtures/{name.lower()}")
    catalog = build_catalog()
    payload = json.dumps(catalog)
    assert "/fixtures/" not in payload
    assert "bio_database_retrieve" in catalog["gene"]["experiment"]["tools"]
    assert catalog["agent"]["agent"] == catalog["gene"]["runtime"]["agent"] == "pi"
    for profile in catalog["piProfiles"].values():
        assert profile["gateway"]["config"]["apiKey"] == "$POOL_API_KEY"
        assert profile["gateway"]["config"]["baseUrl"] == ""

    config_path = tmp_path / "gene.yaml"
    gene = {
        "defaults": ["_self_"],
        **catalog["gene"],
        "research_protocol": catalog["optional"]["research_protocol"],
    }
    gene["runtime"]["session"]["timeout_s"] = 420
    gene["runtime"]["audit"].update(enabled=True, diana_results_dir="./observations")
    gene["retrieval"]["mode"] = "replay"
    gene["retrieval"]["cache_ttl_s"] = 7200
    config_path.write_text(yaml.safe_dump(gene, sort_keys=False), encoding="utf-8")
    result = load_gene_discovery_run_config(config_path, validate_inputs=False)
    assert result.session_timeout_s == 420
    assert result.retrieval.mode == "replay"
    assert result.retrieval.cache_ttl_s == 7200
    assert result.research_protocol.name == "hypothesis_loop_v1"
    assert result.pi_audit.enabled
    assert result.pi_audit.diana_results_dir == tmp_path / "observations"
    assert result.agent == "pi" and result.experiment.model == "qwen-gateway/qwen3.8-27b-fp8"
    assert AgentOnlyConfig.model_validate(catalog["agent"]).agent == "pi"


def test_agent_editor_uses_its_own_prompts_and_output(monkeypatch):
    compose = settings_catalog.compose_config_mapping

    def configured_agent(path):
        config = compose(path)
        config["prompts"]["system"] = "Agent-only test instruction."
        config["output_directory"] = "./agent-only-custom"
        return config

    monkeypatch.setattr(settings_catalog, "compose_config_mapping", configured_agent)
    catalog = build_catalog()
    assert catalog["agent"]["prompts"]["system"] == "Agent-only test instruction."
    assert catalog["agent"]["output_directory"] == "./agent-only-custom"
    assert catalog["gene"]["experiment"]["prompts"]["system"] != "Agent-only test instruction."


def test_editor_embeds_configuration_as_data():
    catalog = build_catalog()
    prompt = "</script><img src=bad>/* APP */"
    catalog["gene"]["experiment"]["prompts"]["system"] = prompt
    page = render_page(catalog)
    data = page.split('<script id="editor-data" type="application/json">', 1)[1].split(
        "</script>", 1
    )[0]
    assert json.loads(data)["gene"]["experiment"]["prompts"]["system"] == prompt
    assert "<img src=bad>" not in page
    assert '<html lang="en">' in page
    assert not re.search(r"[\u3400-\u9fff]", page)


def test_editor_linked_edits_and_explicit_seed_repair(tmp_path, monkeypatch):
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js is needed to exercise the offline editor scripts")
    payload = json.dumps(build_catalog())
    bootstrap = (
        f"const document = {{getElementById: () => ({{textContent: {json.dumps(payload)}}})}};"
    )
    scripts = [
        (STATIC / name).read_text(encoding="utf-8")
        for name in ("config.js", "edit_rules.js", "flow.js")
    ]
    assertions = """
const assert = require('node:assert/strict');
const endpoint = 'https://gateway.example/v1';
const completeGateway = (profile) => {
  const draft = fresh(profile);
  applyEdit(profile, draft, 'gateway.config.baseUrl', endpoint);
  return draft;
};
assert.deepEqual(validate('gene', fresh('gene'), new Map()), []);
const malformedEndpoint = fresh('gene');
applyEdit('gene', malformedEndpoint, 'gateway.config.baseUrl', 'https://example.com/v1?key=value');
assert.ok(validate('gene', malformedEndpoint, new Map())
  .some(({path}) => path === 'gateway.config.baseUrl'));
const ranking = completeGateway('ranking');
assert.equal(ranking.workflow.evo2_enabled, false);
assert.equal(ranking.workflow.runtime.pi_version, '1.5.0');
assert.equal(ranking.workflow.splits['split-2'].database_weight, 0.1);
assert.equal(applyEdit('ranking', ranking, 'gateway.id', 'new-qwen')[0], 'workflow.runtime.model');
assert.equal(ranking.workflow.runtime.model, 'new-qwen/qwen3.8-27b-fp8');
applyEdit('ranking', ranking, 'workflow.runtime.reasoning_effort', 'low');
applyEdit('ranking', ranking, 'workflow.runtime.served_checkpoint_revision', 'operator-release-7');
for (const {path} of allFields('ranking', ranking)) {
  if (path.endsWith('.sha256')) applyEdit('ranking', ranking, path, 'a'.repeat(64));
}
assert.equal(ranking.workflow.evaluation.effects, null);
assert.equal(ranking.workflow.evaluation.parquet_member, null);
applyEdit('ranking', ranking, 'pi.retry.maxRetries', -1);
assert.ok(validate('ranking', ranking, new Map()).some(({path}) => path === 'pi.retry.maxRetries'));
applyEdit('ranking', ranking, 'pi.retry.maxRetries', 2);
applyEdit('ranking', ranking, 'gateway.config.models.0.samplingParams', {
  temperature: 0.4, top_p: 0.8,
});
const rankingFiles = makeFiles('ranking', ranking);
assert.match(rankingFiles['frozen-ranking.yaml'], /reasoning_effort: "low"/);
assert.equal(JSON.parse(rankingFiles['models.json']).providers['new-qwen'].baseUrl, endpoint);
assert.deepEqual(
  descriptor('workflow.runtime.reasoning_effort', 'low').choices, catalog.reasoningEfforts,
);
assert.ok(flowFor('ranking').edges.some(({from,to}) => from === 'splits' && to === 'evidence'));
const draft = completeGateway('gene');
assert.deepEqual(applyEdit('gene', draft, CALLS_PATH, 5), [ROUND_PATH]);
assert.equal(read(draft, ROUND_PATH), 5);
assert.deepEqual(read(draft, SEEDS_PATH), [42, 43, 44, 45]);
const repair = suggestedEdits('gene', draft, validate('gene', draft, new Map()))[0];
assert.equal(repair.path, SEEDS_PATH);
assert.deepEqual(repair.value, [42, 43, 44, 45, 46]);
applyEdit('gene', draft, repair.path, repair.value);
applyEdit('gene', draft, 'enabled.retrieval', false);
assert.equal(read(draft, TOOL_LIST).includes(RETRIEVAL_TOOL), false);
applyEdit('gene', draft, TOOL_LIST, [...read(draft, TOOL_LIST), RETRIEVAL_TOOL]);
assert.equal(draft.enabled.retrieval, true);
assert.equal(draft.enabled.analysis, false);
assert.deepEqual(validate('gene', draft, new Map()), []);
assert.deepEqual(changedSettings('gene', draft, completeGateway('gene')).map(({path}) => path), [
  ROUND_PATH, CALLS_PATH, SEEDS_PATH,
]);
for (const profile of ['ranking', 'gene', 'agent']) {
  const flow = flowFor(profile);
  const keys = flow.lanes.flatMap(([, entries]) => entries.map(([key]) => key));
  assert.deepEqual([...keys].sort(), Object.keys(sectionsFor(profile)).sort());
  assert.ok(flow.edges.every(({from, to}) => keys.includes(from) && keys.includes(to)));
  assert.ok(keys.every((key) => flowDetails(profile, key).length > 0));
}
const workspace = fresh('gene');
applyEdit('gene', workspace, 'workflow.output.directory', './observed-run');
assert.deepEqual(changedSettings('gene', workspace, fresh('gene')).map(({path}) => path),
  ['workflow.output.directory']);

const scoring = fresh('gene');
assert.match(makeFiles('gene', scoring)['gene-discovery.yaml'], /grading: "bio_perturb_hd"/);
assert.deepEqual(applyEdit('gene', scoring, GRADING_BUDGET, 0.12), [PROPOSAL_BUDGET]);
assert.equal(read(scoring, PROPOSAL_BUDGET), 0.12);
assert.ok(relatedSettings('gene', scoring, GRADING_BUDGET, [PROPOSAL_BUDGET])
  .some(({fields}) => fields.includes('workflow.experiment.task.proposal_top_k')));
assert.match(makeFiles('gene', scoring)['gene-discovery.yaml'], /budget_fraction: 0.12/);
applyEdit('gene', scoring, `${GRADING_OPTIONS}.sandbox.memory`, 'unbounded');
assert.ok(validate('gene', scoring, new Map()).some(({path}) => path.endsWith('.sandbox.memory')));

const audit = completeGateway('gene');
assert.equal(fieldIsActive(audit, 'workflow.runtime.audit.diana_results_dir'), false);
assert.ok(!makeFiles('gene', audit)['gene-discovery.yaml'].includes('diana_results_dir'));
applyEdit('gene', audit, 'workflow.runtime.audit.enabled', true);
applyEdit('gene', audit, 'workflow.runtime.audit.diana_results_dir', './observations');
assert.deepEqual(validate('gene', audit, new Map()), []);
assert.ok(makeFiles('gene', audit)['gene-discovery.yaml'].includes('./observations'));
assert.equal(fieldIsActive(audit, 'workflow.runtime.audit.diana_results_dir'), true);
const agent = completeGateway('agent');
assert.ok(!draft.piExtra);
const template = agent.workflow.prompts.user_template;
applyEdit('agent', agent, 'workflow.prompts.user_template', template + '}');
assert.ok(validate('agent', agent, new Map())
  .some(({path}) => path === 'workflow.prompts.user_template'));
applyEdit('agent', agent, 'workflow.prompts.user_template', template + ' {{{payload:}}}');
assert.deepEqual(validate('agent', agent, new Map()), []);
applyEdit('agent', agent, 'workflow.output_directory', './observed-agent');
agent.workflow.public_evidence = {alpha: 1, beta: {first: 1, second: 2}};
const baseline = clone(agent);
agent.workflow.public_evidence = {beta: {second: 2, first: 1}, alpha: 1};
assert.deepEqual(changedSettings('agent', agent, baseline), []);
const replay = fresh('gene');
applyEdit('gene', replay, 'enabled.retrieval', false);
for (const [path, value] of genePresets.replay.edits) applyEdit('gene', replay, path, value);
assert.equal(read(replay, TOOL_LIST).includes(RETRIEVAL_TOOL), true);
assert.equal(replay.workflow.retrieval.mode, 'replay');
applyEdit('gene', replay, 'gateway.id', 'fixture-gateway');
const files = makeFiles('gene', replay);
assert.ok(files['gene-discovery.yaml'].includes('fixture-gateway/qwen3.8-27b-fp8'));
assert.equal(JSON.parse(files['models.json']).providers['fixture-gateway'].apiKey, '$POOL_API_KEY');
applyEdit('agent', agent, 'gateway.config.models.0.id', 'test-model');
assert.equal(agent.workflow.model, 'qwen-gateway/test-model');
const agentFiles = makeFiles('agent', agent);
applyEdit('agent', agent, 'pi.compaction.reserveTokens', 262144);
assert.equal(validate('agent', agent, new Map())[0].path, 'pi.compaction.reserveTokens');
process.stdout.write(JSON.stringify({ranking:rankingFiles,gene:files,agent:agentFiles}));
"""
    process = subprocess.run(
        [node],
        input="\n".join([bootstrap, *scripts, assertions]),
        text=True,
        check=True,
        stdout=subprocess.PIPE,
    )
    exports = json.loads(process.stdout)
    for profile, files in exports.items():
        directory = tmp_path / profile
        (directory / "pi").mkdir(parents=True)
        for name, content in files.items():
            path = directory / ("pi" if name.endswith(".json") else "") / name
            path.write_text(content, encoding="utf-8")

    ranking_path = tmp_path / "ranking" / "frozen-ranking.yaml"
    ranking = load_ranking_config(ranking_path)
    assert ranking.evaluation.effects is None
    assert ranking.runtime.reasoning_effort == "low"
    assert ranking.runtime.served_checkpoint_revision == "operator-release-7"
    profile = load_pi_profile(
        ranking_path.parent / ranking.runtime.pi_settings,
        ranking_path.parent / ranking.runtime.pi_models,
        ranking.runtime.model,
        environment={"POOL_API_KEY": "private-key"},
    )
    assert profile.provider == "new-qwen"
    assert profile.settings["retry"]["maxRetries"] == 2
    assert profile.provenance["model"]["samplingParams"] == {"temperature": 0.4, "top_p": 0.8}
    assert "private-key" not in json.dumps(profile.provenance)
    assert "POOL_API_KEY" not in json.dumps(profile.provenance)

    gene_path = tmp_path / "gene" / "gene-discovery.yaml"
    for name in ("BIO_STATE_MODEL_DIR", "BIO_STATE_MODEL_BINDING", "BIO_PERTURBHD_PARQUET"):
        monkeypatch.setenv(name, str(tmp_path / name.lower()))
    gene = load_gene_discovery_run_config(gene_path, validate_inputs=False)
    assert gene.pi_settings == gene_path.parent / "pi/settings.json"
    assert gene.pi_models == gene_path.parent / "pi/models.json"
    assert gene.retrieval.mode == "replay"
    assert gene.experiment.model == "fixture-gateway/qwen3.8-27b-fp8"

    agent_path = tmp_path / "agent" / "agent-only.yaml"
    agent = AgentOnlyConfig.model_validate(yaml.safe_load(agent_path.read_text(encoding="utf-8")))
    assert agent.output_directory == "./observed-agent"
    assert agent.pi_settings == "./pi/settings.json"
    assert agent.pi_models == "./pi/models.json"
    assert agent.model == "qwen-gateway/test-model"


def test_pi_profile_requires_matching_model_and_rejects_untracked_overrides(tmp_path):
    source = settings_catalog.EXAMPLES
    settings_path = source / "pi_frozen_settings.json"
    models_path = source / "pi_frozen_models.json"
    model = "qwen-gateway/qwen3.8-27b-fp8"
    with pytest.raises(ValueError, match="match the launcher model"):
        load_pi_profile(settings_path, models_path, "qwen-gateway/wrong-model")
    with pytest.raises(ValueError, match="missing Pi environment variables"):
        load_pi_profile(
            settings_path,
            models_path,
            model,
            environment={"BIO_PI_BASE_URL": "https://example.com/v1"},
        )
    profile = load_pi_profile(
        settings_path,
        models_path,
        model,
        environment={"BIO_PI_BASE_URL": "https://example.com/v1", "POOL_API_KEY": "private-key"},
    )
    assert profile.settings["compaction"]["enabled"] is False
    assert profile.settings["retry"]["maxRetries"] == 1
    assert profile.provenance["model"]["samplingParams"] == {"temperature": 1, "top_p": 0.95}
    stage = profile.stage(tmp_path / "profile")
    assert json.loads((stage / "models.json").read_text()) == profile.models

    settings = json.loads(settings_path.read_text())
    settings["compaction"]["enabled"] = "false"
    invalid_settings = tmp_path / "invalid-settings.json"
    invalid_settings.write_text(json.dumps(settings), encoding="utf-8")
    with pytest.raises(ValueError, match=r"compaction\.enabled"):
        load_pi_profile(invalid_settings, models_path, model)

    models = json.loads(models_path.read_text())
    models["providers"]["qwen-gateway"]["models"][0]["samplingParams"]["model"] = "other-model"
    invalid_models = tmp_path / "invalid-models.json"
    invalid_models.write_text(json.dumps(models), encoding="utf-8")
    with pytest.raises(ValueError, match=r"samplingParams\.model"):
        load_pi_profile(settings_path, invalid_models, model)
