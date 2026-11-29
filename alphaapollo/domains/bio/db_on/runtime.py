"""Own the current Pi runtime and resident STATE workers for archived DB-on tasks."""

from __future__ import annotations

import hmac
import json
import os
import secrets
import sys
import threading
from contextlib import ExitStack
from copy import deepcopy
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import yaml

from alphaapollo.domains.bio.tools.state_runtime import ResidentStateRuntime, StateExecutionSettings
from alphaapollo.domains.bio.tools.vc import SandboxedVCPredictor
from alphaapollo.reasoning.agents import AgentTask
from alphaapollo.reasoning.agents.external import session_factory
from alphaapollo.reasoning.agents.external.agents.pi import probe_pi_cli_version
from alphaapollo.reasoning.agents.external_agent_runtime import ExternalAgentRuntime
from alphaapollo.records.workflow import StepResult
from alphaapollo.records.workflow.checkpoints import IncrementalWorkflowRecorder
from alphaapollo.tool_execution import ArtifactStore, ExecutionContext, ToolRequest
from alphaapollo.tool_execution.sandbox.base import VC_SANDBOX_PROFILE

from .episode import Episode, save
from .evidence import reduce_matrix
from .inputs import Deployment, FrozenCell, require, sha

INSTRUCTION = (
    "You are evaluating the supplied {cell_line} Hallmark ranking. "
    "Only use apollo_action. To inspect frozen database scores, call query_database once. "
    "Use state_predict at least once and at most three times, up to five distinct supported "
    "candidate IDs per call. Select candidates whose replicated measurements could clarify "
    "the top of the ranking, including candidates with discordant STATE and database evidence. "
    "The tool runs fresh STATE and recomputes the full ranking after validating the new matrix. "
    "After successful evidence collection call finalize. Do not submit your own scores."
)


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def do_POST(self):
        owner = self.server.owner
        if not hmac.compare_digest(self.headers.get("Authorization", ""), "Bearer " + owner.token):
            self.send_error(403)
            return
        episode = owner.episodes.get(self.path)
        if episode is None:
            self.send_error(404)
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
            require(0 < size <= 4096, "invalid action request length")
            body = json.loads(self.rfile.read(size))
            with episode.lock:
                episode.attempts += 1
                require(episode.attempts <= owner.config.max_tool_attempts, "tool budget exhausted")
                result = episode.call(body["action"], body.get("candidates", []))
        except Exception as error:
            with (episode.output / "tool-errors.jsonl").open("a") as stream:
                stream.write(
                    json.dumps({"type": type(error).__name__, "message": str(error)}) + "\n"
                )
            result = {"error": str(error)}
        try:
            payload = json.dumps(result, allow_nan=False).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            self.wfile.flush()
        finally:
            if result.get("final") is True:
                episode.terminal.set()


class _TerminalSession:
    """Delegate Pi execution and stop its process after the accepted final action."""

    def __init__(self, create, terminal):
        self.session, self.terminal = create(), terminal

    def run(self, task, *, workspace):
        return self.session.run(task, workspace=workspace, cancel=self.terminal)

    def close(self):
        self.session.close()


class DBOnRuntime:
    """Keep one verified worker per selected cell for the lifetime of the caller."""

    def __init__(self, config_path: Path):
        self.path = config_path.resolve()
        self.config = Deployment.model_validate(yaml.safe_load(self.path.read_text()))
        provider, _, model = self.config.model.partition("/")
        require(provider and model == "qwen3.8-27b-fp8", "expected Qwen3.8-27B-FP8")
        self.provider = provider
        self.cells = {
            name: FrozenCell(name, cfg, self.path.parent) for name, cfg in self.config.cells.items()
        }
        self.agent_dir = (self.path.parent / self.config.pi_agent_dir).resolve()
        settings = json.loads((self.agent_dir / "settings.json").read_text())
        models = json.loads((self.agent_dir / "models.json").read_text())
        definition = models["providers"][provider]["models"]
        require(
            len(definition) == 1
            and definition[0]["id"] == model
            and definition[0]["contextWindow"] == 262144
            and definition[0]["maxTokens"] == 4096,
            "Pi model profile differs from the original 262144/4096-token configuration",
        )
        require(
            definition[0]["compat"]["supportsReasoningEffort"] is True
            and definition[0]["compat"]["thinkingFormat"] == "openai"
            and not definition[0]["samplingParams"],
            "restore original reasoning_effort transport and native sampling defaults",
        )
        require(
            not settings["compaction"]["enabled"] and not settings["retry"]["enabled"],
            "original Pi workflow disables compaction and automatic retries",
        )
        self.settings, self.models = settings, models
        self.compaction = settings["compaction"]
        self.stack = ExitStack()
        self.workers = {}
        self.episodes = {}
        self.lock = threading.Lock()
        self.token = secrets.token_hex(32)
        self.server = None
        self.closed = False

    def __enter__(self):
        require(not self.closed and self.server is None, "runtime cannot be reopened")
        require(probe_pi_cli_version() == "1.5.0", "four-cell DB-on requires Pi 1.5.0")
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.server.daemon_threads = True
        self.server.owner = self
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        if self.closed:
            return
        self.closed = True
        try:
            if self.server is not None:
                self.server.shutdown()
                self.server.server_close()
        finally:
            self.stack.close()

    def public_task(self, cell: str, split: int, hallmark: str) -> dict:
        return self.cells[cell].problem(split, hallmark)

    def _worker(self, cell: FrozenCell, output: Path):
        with self.lock:
            if cell.name not in self.workers:
                binding = cell.binding
                profile = VC_SANDBOX_PROFILE.with_overrides(
                    image=binding.image_reference, gpus=(self.config.gpu,), timeout_seconds=900
                )
                worker = self.stack.enter_context(
                    ResidentStateRuntime(
                        profile=profile,
                        checkpoint_sha256=binding.checkpoint_sha256,
                        model_spec_digest=binding.model_spec_digest,
                        settings=StateExecutionSettings(
                            mode="resident",
                            gpu_memory_limit_gib=self.config.memory_gib,
                            min_free_gib=self.config.min_free_gib,
                        ),
                    )
                )
                self.workers[cell.name] = worker
                save(output / "state-worker.json", worker.manifest)
            return self.workers[cell.name]

    def _append(self, cell, genes, seed, output):
        worker = self.workers[cell.name]
        tsv = output / "candidates.tsv"
        tsv.write_text("perturbation\tnum_cells\n" + "".join(f"{g}\t64\n" for g in genes))
        store = ArtifactStore(output / "artifacts")
        binding = cell.binding
        predictor = SandboxedVCPredictor(
            artifact_store=store,
            basal_path=cell.basal,
            candidate_tsv=tsv,
            pert_col="gene",
            control_perturbation="non-targeting",
            gpus=(self.config.gpu,),
            expected_checkpoint_sha256=binding.checkpoint_sha256,
            expected_model_spec_digest=binding.model_spec_digest,
            tool_contract_version=binding.runtime_binding.tool_contract_version,
            gpu_count=binding.gpu_count,
            seed=seed,
            profile=worker.profile,
            state_runtime=worker,
        )
        prediction = predictor(
            basal_artifact=predictor.basal_artifact,
            candidate_ids=tuple(genes),
            request=ToolRequest(call_id=output.name, tool_id="state_predict"),
            context=ExecutionContext(session_id=output.parent.name, branch_id=output.name),
        )
        path = store.root / prediction.predicted_cells.location
        store.verify(prediction.predicted_cells)
        delta = reduce_matrix(path, cell, genes)
        return delta, {
            "predicted_cells": str(path),
            "raw_sha256": prediction.predicted_cells.hash,
            "checkpoint_sha256": binding.checkpoint_sha256,
            "sandbox_receipt": prediction.sandbox_receipt,
        }

    def run(self, *, cell: str, split: int, hallmark: str, output: Path):
        require(self.server is not None and not self.closed, "enter the runtime before execution")
        identity = f"{cell}-split-{split}-{hallmark}"
        episode = Episode(self.cells[cell], split, hallmark, output, self._append)
        episode.lock, episode.attempts = threading.Lock(), 0
        episode.terminal = threading.Event()
        self._worker(self.cells[cell], output)
        route = "/tool/" + secrets.token_hex(16)
        self.episodes[route] = episode
        agent_dir = output / "pi-agent"
        agent_dir.mkdir(mode=0o700)
        settings = deepcopy(self.settings)
        if cell != "K562":
            settings["retry"].update(enabled=True, maxRetries=1)
            settings["retry"]["provider"]["maxRetries"] = 0
        for name, value in (("settings.json", settings), ("models.json", self.models)):
            path = agent_dir / name
            save(path, value)
            path.chmod(0o600)
        environment = {
            **os.environ,
            "PI_CODING_AGENT_DIR": str(agent_dir),
            "ALPHAAPOLLO_DB_ON_TOKEN": self.token,
        }
        recorder = IncrementalWorkflowRecorder(output / "trajectory")
        save(
            output / "execution.json",
            {
                "deployment_sha256": sha(self.path),
                "pi_version": "1.5.0",
                "model": self.config.model,
                "reasoning_effort": "medium",
                "max_output_tokens": 4096,
                "max_model_attempts": 2,
                "pi_settings_sha256": sha(agent_dir / "settings.json"),
                "pi_models_sha256": sha(agent_dir / "models.json"),
                "initial_evidence": "verified_archived_STATE_vc64",
                "fresh_state_append_required": True,
                "terminal_action": "accepted_finalize",
                "pi_retry": settings["retry"],
            },
        )
        try:
            for attempt in (1, 2):
                audit = output / f"pi-audit-{attempt}"
                audit.mkdir(mode=0o700)
                options = {
                    "model": self.config.model,
                    "provider": self.provider,
                    "thinking": "medium",
                    "timeout_s": self.config.timeout_s,
                    "tool_mode": "no_builtin",
                    "isolate_discovery": True,
                    "compaction": self.compaction,
                    "audit_directory": audit,
                    "env": environment,
                    "mcp_servers": {
                        "apollo-bio": {
                            "command": sys.executable,
                            "args": [
                                "-m",
                                "alphaapollo.domains.bio.db_on.tool_server",
                                f"http://127.0.0.1:{self.server.server_port}{route}",
                            ],
                        }
                    },
                }
                create = session_factory("pi", options)
                runtime = ExternalAgentRuntime(
                    partial(_TerminalSession, create, episode.terminal),
                    agent="pi",
                    model=self.config.model,
                    workspace_root=output / "workspace",
                    keep_workspaces=True,
                )
                try:
                    instruction = INSTRUCTION.format(cell_line=cell)
                    if cell != "K562" and episode.successes:
                        instruction += (
                            " This session is resuming the same episode. The QC-passing appends in "
                            "successful_appends already satisfy the minimum. "
                            "At most remaining_calls "
                            "additional calls are available. "
                            "Query the database if database_queried is "
                            "false, then call finalize when ready."
                        )
                    result = runtime.run(
                        AgentTask(
                            task_id=identity, system=instruction, prompt=json.dumps(episode.frame())
                        )
                    )
                finally:
                    runtime.close()
                recorder.record(
                    StepResult(
                        input_id=identity,
                        step_id=f"db-on-{attempt}",
                        role="scientist",
                        iteration=attempt,
                        branch_index=0,
                        output=result,
                    )
                )
                if episode.final:
                    break
            require(
                episode.final, f"{identity}: Pi did not finalize a QC-passing live STATE append"
            )
            observed = result.metadata["external"]
            require(
                observed.get("identity_consistent") is True
                and observed.get("provider") == self.provider
                and observed.get("model") == "qwen3.8-27b-fp8",
                "Pi model identity mismatch",
            )
            return {
                "task": episode.problem,
                "output_directory": str(output),
                "candidate_ids": episode.ids,
                "scores": episode.ranking().tolist(),
                "append_calls": episode.successes,
                "database_queries": episode.queries,
            }
        finally:
            self.episodes.pop(route, None)
