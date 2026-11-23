import json
import shutil
import subprocess

import pytest
import yaml

from examples.bio.config import load_gene_discovery_run_config
from examples.bio.run_agent_only import AgentOnlyConfig
from examples.bio.workflow_settings.catalog import build_catalog
from examples.bio.workflow_settings.page import PI_SETTINGS, STATIC, render_page


def test_catalog_round_trips_through_current_launchers(tmp_path, monkeypatch):
    for name in ("BIO_STATE_MODEL_DIR", "BIO_STATE_MODEL_BINDING", "BIO_PERTURBHD_PARQUET"):
        monkeypatch.setenv(name, f"/fixtures/{name.lower()}")
    catalog = build_catalog()
    payload = json.dumps(catalog)
    assert "/fixtures/" not in payload
    assert "bio_database_retrieve" in catalog["gene"]["experiment"]["tools"]
    assert catalog["agent"]["agent"] == catalog["gene"]["runtime"]["agent"] == "pi"
    assert catalog["gateway"]["config"]["apiKey"] == "$POOL_API_KEY"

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


def test_editor_linked_edits_and_explicit_seed_repair():
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js is needed to exercise the offline editor scripts")
    payload = json.dumps({**build_catalog(), "pi": PI_SETTINGS})
    bootstrap = (
        f"const document = {{getElementById: () => ({{textContent: {json.dumps(payload)}}})}};"
    )
    scripts = [
        (STATIC / name).read_text(encoding="utf-8")
        for name in ("config.js", "edit_rules.js", "flow.js")
    ]
    assertions = """
const assert = require('node:assert/strict');
const ranking = fresh('ranking');
assert.equal(ranking.workflow.evo2_enabled, false);
assert.equal(ranking.workflow.runtime.pi_version, '1.5.0');
assert.equal(ranking.workflow.splits['split-2'].database_weight, 0.1);
assert.equal(applyEdit('ranking', ranking, 'gateway.id', 'new-qwen')[0], 'workflow.runtime.model');
assert.equal(ranking.workflow.runtime.model, 'new-qwen/qwen3.8-27b-fp8');
assert.equal(fieldIsActive(ranking, 'workflow.splits.split-1.legacy_predictions.sha256'), false);
applyEdit('ranking', ranking, 'enabled.legacy', true);
assert.equal(fieldIsActive(ranking, 'workflow.splits.split-1.legacy_predictions.sha256'), true);
assert.ok(own(makeFiles('ranking', ranking), 'frozen-ranking.yaml'));
assert.ok(flowFor('ranking').edges.some(({from,to}) => from === 'splits' && to === 'evidence'));
const draft = fresh('gene');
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
assert.deepEqual(changedSettings('gene', draft, fresh('gene')).map(({path}) => path), [
  ROUND_PATH, CALLS_PATH, SEEDS_PATH,
]);
for (const profile of ['gene', 'agent']) {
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

const audit = fresh('gene');
assert.equal(fieldIsActive(audit, 'workflow.runtime.audit.diana_results_dir'), false);
assert.ok(!makeFiles('gene', audit)['gene-discovery.yaml'].includes('diana_results_dir'));
applyEdit('gene', audit, 'workflow.runtime.audit.enabled', true);
applyEdit('gene', audit, 'workflow.runtime.audit.diana_results_dir', './observations');
assert.deepEqual(validate('gene', audit, new Map()), []);
assert.ok(makeFiles('gene', audit)['gene-discovery.yaml'].includes('./observations'));
assert.equal(fieldIsActive(audit, 'workflow.runtime.audit.diana_results_dir'), true);
const agent = fresh('agent');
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
applyEdit('agent', agent, 'pi.compaction.reserveTokens', 262144);
assert.equal(validate('agent', agent, new Map())[0].path, 'pi.compaction.reserveTokens');
"""
    subprocess.run(
        [node], input="\n".join([bootstrap, *scripts, assertions]), text=True, check=True
    )
