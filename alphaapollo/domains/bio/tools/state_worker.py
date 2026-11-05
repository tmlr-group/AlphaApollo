"""Packaged, single-owner STATE process; the client never imports the model runtime."""

from __future__ import annotations

import argparse
import json
import pickle
import shutil
import socket
import subprocess
import sys
import time
import traceback
from copy import deepcopy
from pathlib import Path

_SOCKET = "/workspace/state-worker.sock"
_VERSION = "state-resident-v1"


class StateEngine:
    """Reuse one verified model while delegating sampling and publication to STATE."""

    def __init__(self, mode: str, memory_gib: int, min_free_gib: int):
        import state_operation as operation
        import torch
        import yaml
        from state.tx.models.state_transition import StateTransitionPerturbationModel as Model

        if mode not in {"resident", "resident_graph"}:
            raise ValueError("unsupported resident execution mode")
        if torch.cuda.device_count() != 1:
            raise ValueError("resident STATE requires exactly one visible GPU")
        torch.set_num_threads(1)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        self.torch, self.operation = torch, operation
        self.min_free_bytes = min_free_gib * 1024**3
        self.memory_bytes = memory_gib * 1024**3
        free, total = torch.cuda.mem_get_info()
        if free < self.min_free_bytes + self.memory_bytes:
            raise RuntimeError("insufficient GPU memory for resident admission and headroom")
        torch.cuda.set_per_process_memory_fraction(self.memory_bytes / total)
        identity = operation.verify_state_image_identity(
            identity_path=operation._IDENTITY,
            mapping_path=operation._PUBLIC_MAPPING,
            model_dir=operation._MODEL_DIR,
        )
        config = yaml.safe_load((Path(operation._MODEL_DIR) / "config.yaml").read_text())
        with (Path(operation._MODEL_DIR) / "var_dims.pkl").open("rb") as handle:
            dims = pickle.load(handle)  # noqa: S301 - verified baked model asset
        model_kwargs = {
            **{
                key: dims[key]
                for key in ("input_dim", "gene_dim", "hvg_dim", "output_dim", "pert_dim")
            },
            **config["model"]["kwargs"],
        }
        torch.manual_seed(config["training"]["train_seed"])
        model = (
            Model.load_from_checkpoint(
                operation._CHECKPOINT, weights_only=False, **deepcopy(model_kwargs)
            )
            .eval()
            .to("cuda")
        )
        model.requires_grad_(False)
        self.identity, self.model, self.graphs = identity, model, {}
        if mode == "resident_graph" and (
            model.cell_sentence_len != 64
            or model.confidence_token is not None
            or model.use_batch_token
        ):
            raise ValueError("CUDA Graph mode requires the validated native 64-cell model")

        # This private process has one baked checkpoint. Native infer still owns
        # grouping, two RNG streams, B=1 windows, clipping and AnnData metadata.
        def cached_model(cls, checkpoint_path, **kwargs):
            if checkpoint_path != operation._CHECKPOINT or kwargs != {
                "weights_only": False,
                **model_kwargs,
            }:
                raise ValueError("native STATE attempted to change the resident model")
            return model

        Model.load_from_checkpoint = classmethod(cached_model)
        original_predict = model.predict_step

        def predict(batch, batch_idx, padded=True, **kwargs):
            self.check_memory()
            if mode == "resident_graph":
                return self.graph_predict(original_predict, batch, batch_idx, padded, kwargs)
            return original_predict(batch, batch_idx, padded=padded, **kwargs)

        model.predict_step = predict
        self.manifest = {
            "version": _VERSION,
            "mode": mode,
            "checkpoint_sha256": identity["model_spec"]["checkpoint_sha256"],
            "model_spec_digest": identity["model_spec_digest"],
            "tool_contract_version": identity["tool_contract_version"],
            "torch_version": str(torch.__version__),
            "dtype": "float32",
            "tf32": False,
            "cpu_threads": 1,
            "gpu_memory_limit_gib": memory_gib,
            "min_free_gib": min_free_gib,
            "prediction_cache": False,
            "state_max_inflight": 1,
        }
        self.check_memory()

    def check_memory(self):
        free, _ = self.torch.cuda.mem_get_info()
        if free < self.min_free_bytes:
            raise RuntimeError("GPU free memory fell below the resident headroom guard")

    def graph_predict(self, predict, batch, batch_idx, padded, kwargs):
        torch = self.torch
        if padded is not False or batch_idx != 0 or kwargs:
            raise ValueError("CUDA Graph requires the native unpadded B=1 inference call")
        tensors = {key: value for key, value in batch.items() if torch.is_tensor(value)}
        if len(batch["ctrl_cell_emb"]) not in {8, 64}:
            raise ValueError("CUDA Graph supports only native 8/64-cell windows")
        key = tuple((name, tuple(value.shape), str(value.dtype)) for name, value in tensors.items())
        if key not in self.graphs:
            static = {name: value.clone() for name, value in tensors.items()}
            capture_batch = {**batch, **static}
            eager = predict(batch, 0, padded=False)
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    predict(capture_batch, 0, padded=False)
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                output = predict(capture_batch, 0, padded=False)
            graph.replay()
            torch.cuda.synchronize()
            for name in ("preds", "pert_cell_counts_preds"):
                if name in eager and not torch.equal(eager[name], output[name]):
                    raise RuntimeError("CUDA Graph predictions differ from eager STATE")
            self.graphs[key] = (graph, static, output)
        graph, static, output = self.graphs[key]
        for name, value in tensors.items():
            static[name].copy_(value)
        graph.replay()
        return {
            **batch,
            **{
                name: output[name] for name in ("preds", "pert_cell_counts_preds") if name in output
            },
        }

    def run(self, request):
        from state._cli._tx._infer import add_arguments_infer, run_tx_infer

        operation = self.operation
        pert, control, celltype, batch, candidates, seed, checkpoint, spec, contract = (
            operation._arguments(request)
        )
        if (checkpoint, spec, contract) != (
            self.manifest["checkpoint_sha256"],
            self.manifest["model_spec_digest"],
            self.manifest["tool_contract_version"],
        ):
            raise ValueError("STATE request identity differs from the resident model")
        parser = argparse.ArgumentParser()
        add_arguments_infer(parser)
        args = parser.parse_args(
            [
                "--model-dir",
                operation._MODEL_DIR,
                "--checkpoint",
                operation._CHECKPOINT,
                "--adata",
                operation._input_path(request, "basal"),
                "--pert-col",
                pert,
                "--celltype-col",
                celltype,
                "--batch-col",
                batch,
                "--control-pert",
                control,
                "--tsv",
                operation._input_path(request, "candidates"),
                "--output",
                str(operation._OUTPUT),
                "--seed",
                str(seed),
                "--quiet",
            ]
        )
        operation._OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        with self.torch.inference_mode():
            run_tx_infer(args)
        self.check_memory()
        return operation._summarize_output(pert, control, candidates, spec, contract)


def _rpc(command):
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
        connection.connect(_SOCKET)
        connection.sendall(command.encode() + b"\n")
        with connection.makefile("rb") as handle:
            payload = json.loads(handle.readline(65536))
    if "error" in payload:
        raise RuntimeError(payload["error"])
    return payload


def serve(mode, memory_gib, min_free_gib):
    import container_entrypoint as entrypoint

    engine = StateEngine(mode, memory_gib, min_free_gib)
    entrypoint.OPERATIONS["state_predict"] = engine.run
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
        listener.bind(_SOCKET)
        listener.listen(1)
        while True:
            with listener.accept()[0] as connection:
                with connection.makefile("rb") as handle:
                    command = handle.readline(32)
                try:
                    if command == b"ready\n":
                        payload = engine.manifest
                    elif command == b"run\n":
                        entrypoint.main(
                            ["state-worker", "/workspace/request.json", "/workspace/result.json"]
                        )
                        payload = {"status": "ok"}
                    else:
                        raise ValueError("invalid STATE worker command")
                except Exception:
                    traceback.print_exc()
                    connection.sendall(b'{"error":"resident STATE failed; discard this worker"}\n')
                    return  # Any execution failure invalidates model and graph state.
                connection.sendall(json.dumps(payload, allow_nan=False).encode() + b"\n")


def transfer(action, path):
    """Only copy fixed STATE job paths; the canonical sandbox verifies their hashes."""
    allowed = {
        "upload": {
            "/workspace/request.json",
            "/workspace/inputs/basal.h5ad",
            "/workspace/inputs/candidates.tsv",
        },
        "download": {"/workspace/result.json", "/workspace/outputs/state-predicted.h5ad"},
    }[action]
    if path not in allowed:
        raise ValueError("STATE transfer path is not allowlisted")
    target = Path(path)
    if target.is_symlink():
        raise ValueError("STATE transfer path is a symlink")
    if action == "upload":
        with target.open("wb") as handle:
            shutil.copyfileobj(sys.stdin.buffer, handle, length=1024 * 1024)
    else:
        if not target.is_file():
            raise ValueError("STATE download is not a regular file")
        with target.open("rb") as handle:
            shutil.copyfileobj(handle, sys.stdout.buffer, length=1024 * 1024)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("start", "serve", "run", "upload", "download"))
    parser.add_argument("--path")
    parser.add_argument("--mode", choices=("resident", "resident_graph"), default="resident")
    parser.add_argument("--gpu-memory-limit-gib", type=int, default=12)
    parser.add_argument("--min-free-gib", type=int, default=12)
    args = parser.parse_args()
    if min(args.gpu_memory_limit_gib, args.min_free_gib) <= 0:
        raise ValueError("GPU memory bounds must be positive integers")
    if args.action in {"upload", "download"}:
        transfer(args.action, args.path)
    elif args.action == "serve":
        serve(args.mode, args.gpu_memory_limit_gib, args.min_free_gib)
    elif args.action == "run":
        _rpc("run")
    else:
        if Path(_SOCKET).exists():
            raise RuntimeError("STATE worker is already present")
        with Path("/workspace/state-worker.log").open("wb") as log:
            process = subprocess.Popen(
                [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "serve",
                    "--mode",
                    args.mode,
                    "--gpu-memory-limit-gib",
                    str(args.gpu_memory_limit_gib),
                    "--min-free-gib",
                    str(args.min_free_gib),
                ],
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=log,
                start_new_session=True,
            )
        deadline = time.monotonic() + 180
        while time.monotonic() < deadline:
            if process.poll() is not None:
                raise RuntimeError("STATE worker startup failed; inspect its container log")
            if Path(_SOCKET).exists():
                print(json.dumps(_rpc("ready"), allow_nan=False))
                return
            time.sleep(0.1)
        process.kill()
        process.wait()
        raise RuntimeError("STATE worker startup timed out")


if __name__ == "__main__":  # pragma: no cover - packaged container program
    main()
