"Port of the completed presage_train operator; run only through the explicit CLI."

import argparse
import ast
import copy
import importlib.metadata
import json
import os
import random
import sys
import time
from pathlib import Path

from .common import (
    launch,
    read,
    require,
    save,
    setup,
    sha,
    verify_presage_config,
    verify_presage_sources,
)


def effective_config(ROOT):
    import numpy as np
    from train import str2bool

    tree = ast.parse((ROOT / "PRESAGE/src/train_presage.py").read_text())
    statements = []
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "args" for t in node.targets
        ):
            break
        if not isinstance(node, (ast.Import, ast.ImportFrom)):
            statements.append(node)
    namespace = {"argparse": argparse, "np": np, "str2bool": str2bool, "json": json}
    exec(
        compile(ast.Module(body=statements, type_ignores=[]), "official_argument_defaults", "exec"),
        namespace,
    )
    defaults = vars(namespace["parser"].parse_args([]))
    supplied = read(ROOT / "PRESAGE/configs/singles_config.json")
    config = {
        k.replace("_", ".", 1): v
        for k, v in supplied.items()
        if v is not None and k not in ["config", "data_config"]
    }
    for key, value in defaults.items():
        if value is not None and key not in config and (key not in ["config", "data_config"]):
            config[key] = value
    config.update(
        {
            "data.seed": str(ROOT / "prepared/splits.json"),
            "data.data_dir": str(ROOT / "prepared"),
            "data.dataset": "replogle_k562_essential_full",
            "model.lr": 0.001,
            "model.pathway_files": (
                "./sample_files/prior_files/sample.knowledge_experimental_v2.txt"
            ),
            "training.eval_test": False,
            "training.offline": True,
            "training.devices": 1,
        }
    )
    return config


def main(root, prior=None, gpu=None):
    ROOT = root
    resource = setup(root, gpu)
    verify_presage_sources(root)
    started = time.monotonic()
    resource.setrlimit(resource.RLIMIT_AS, (96 * 1024**3, 96 * 1024**3))
    import numpy as np
    import pandas as pd
    import pytorch_lightning as pl
    import scanpy as sc
    import torch
    from pytorch_lightning.callbacks import Callback, EarlyStopping, ModelCheckpoint
    from pytorch_lightning.loggers import CSVLogger

    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("medium")
    sys.path.insert(0, str(ROOT / "PRESAGE/src"))
    from model_harness import ModelHarness
    from presage import PRESAGE
    from presage_datamodule import ReploglePRESAGEDataModule
    from train import parse_config, set_seed

    prepared = read(ROOT / "prepared/receipt.json")
    require(
        prepared["status"] == "verified" and prepared["test_observed_cells_in_model_input"] == 0,
        "Frozen baseline contract violated",
    )
    for name, digest in prepared["prepared_sha256"].items():
        require(sha(ROOT / "prepared" / name) == digest, "Frozen baseline contract violated")
    protocol = read(ROOT / "protocol.json")
    require(
        sha(ROOT / "protocol.json") == prepared["protocol_sha256"],
        "Frozen baseline contract violated",
    )
    knowledge = read(ROOT / "knowledge-inputs.json")
    for name, digest in knowledge.items():
        require(sha(ROOT / "PRESAGE" / name) == digest, "Frozen baseline contract violated")
    axis = read(ROOT / "prepared/gene-axis.json")
    splits = read(ROOT / "prepared/splits.json")
    config = parse_config(effective_config(ROOT))
    verify_presage_config(config, ROOT)
    require(not config["hyperparameter_tune"]["sweep"], "Frozen baseline contract violated")
    require(
        config["data"]["use_pseudobulk"] and (not config["data"]["noisy_pseudobulk"]),
        "Frozen baseline contract violated",
    )
    out = ROOT / "training"
    out.mkdir(exist_ok=True)
    require(not (out / "complete.json").exists(), "Training/inference already completed")
    save(out / "effective-config.json", config)
    seed = config["training"].get("seed", 42)
    set_seed(seed)
    os.chdir(ROOT / "PRESAGE")

    class FrozenDataModule(ReploglePRESAGEDataModule):
        def prepare_data(self):
            pass

        def load_preprocessed(self):
            data = sc.read_h5ad(ROOT / "prepared/train-val.h5ad")
            data.X = data.X.toarray()
            require(
                not set(data.obs.perturbation).intersection(protocol["candidate_ids"]),
                "Frozen baseline contract violated",
            )
            self.n_genes = data.shape[1]
            self.var_names = data.var_names
            self.degs = {p: [] for p in axis["full_benchmark_perturbation_ids"]}
            self.seed = "official-split-1"
            self.pclust_file = None
            self.gs_file = None
            self.ncells_per_perturbation_file = None
            self.pseudobulk = (
                pd.DataFrame(data.X, index=data.obs.perturbation, columns=data.var_names)
                .groupby(level=0)
                .mean()
            )
            self.centered_pseudobulk = self.pseudobulk - self.pseudobulk.loc["control"]
            return data

    data_config = copy.deepcopy(config["data"])
    source = data_config.pop("source")
    latent = data_config.pop("latent_dim")
    split_path = data_config.pop("seed")
    require(latent in ["None", None], "Unexpected latent PCA configuration needs audit")
    dm = FrozenDataModule.from_config(data_config)
    dm.do_test_eval = False
    dm.set_seed(split_path)
    dm.setup("fit")
    model_config = copy.deepcopy(config["model"])
    model_config.update({"source": source, "dataset": data_config["dataset"], "pca_dim": None})
    save(
        out / "progress.json",
        {
            "stage": "building_gene_embeddings",
            "train": len(splits["train"]),
            "val": len(splits["val"]),
            "physical_gpu": gpu,
            "updated_epoch": time.time(),
        },
    )
    model = PRESAGE(model_config, dm, dm.pert_covariates.shape[1], dm.n_genes)
    if hasattr(model, "custom_init"):
        model.custom_init()
    np.save(out / "gene-embeddings.npy", model.gene_embeddings.detach().cpu().numpy())
    harness = ModelHarness(model, dm, model_config)

    class Progress(Callback):
        def on_validation_epoch_end(self, trainer, module):
            values = {
                k: float(v.detach().cpu())
                for k, v in trainer.callback_metrics.items()
                if torch.is_tensor(v) and v.numel() == 1
            }
            save(
                out / "progress.json",
                {
                    "stage": "training",
                    "epoch": trainer.current_epoch,
                    "global_step": trainer.global_step,
                    "metrics": values,
                    "updated_epoch": time.time(),
                    "physical_gpu": gpu,
                },
            )

        def on_save_checkpoint(self, trainer, module, checkpoint):
            checkpoint["reproduction_rng"] = {
                "python": random.getstate(),
                "numpy": np.random.get_state(),
                "torch": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state_all(),
            }

        def on_load_checkpoint(self, trainer, module, checkpoint):
            self.rng = checkpoint.get("reproduction_rng")

        def on_train_start(self, trainer, module):
            if getattr(self, "rng", None):
                random.setstate(self.rng["python"])
                np.random.set_state(self.rng["numpy"])
                torch.set_rng_state(self.rng["torch"])
                torch.cuda.set_rng_state_all(self.rng["cuda"])

    checkpoint = ModelCheckpoint(
        dirpath=out / "checkpoints",
        filename="epoch-{epoch:04d}-val-{val_loss:.6f}",
        monitor="val_loss",
        mode="min",
        save_top_k=1,
        save_last=True,
    )
    stopping = EarlyStopping(
        monitor="val_loss", min_delta=1e-06, patience=10, verbose=True, mode="min"
    )
    training_config = {
        k: v
        for k, v in config["training"].items()
        if k
        not in [
            "seed",
            "offline",
            "eval_test",
            "predictions_file",
            "embedding_file",
            "attention_file",
        ]
    }
    training_config.update(
        {
            "accelerator": "gpu",
            "devices": 1,
            "enable_progress_bar": False,
            "max_time": "00:12:00:00",
        }
    )
    torch.autograd.set_detect_anomaly(True)
    trainer = pl.Trainer(
        logger=CSVLogger(str(out / "logs"), name="presage"),
        log_every_n_steps=3,
        num_sanity_val_steps=10,
        callbacks=[stopping, checkpoint, Progress()],
        reload_dataloaders_every_n_epochs=1,
        gradient_clip_val=0.1,
        **training_config,
    )
    latest = out / "checkpoints/last.ckpt"
    trainer.fit(harness, datamodule=dm, ckpt_path=str(latest) if latest.exists() else None)
    require(checkpoint.best_model_path, "Frozen baseline contract violated")
    require(
        stopping.stopped_epoch > 0 or trainer.current_epoch >= training_config["max_epochs"],
        "Wall-time limit reached before convergence; resume from last.ckpt",
    )
    best = Path(checkpoint.best_model_path)
    payload = torch.load(best, map_location="cpu", weights_only=False)
    harness.load_state_dict(payload["state_dict"])
    harness.to("cuda").eval()
    model.current_batch = 0
    prediction_ids = sorted(set(splits["train"] + protocol["candidate_ids"]))
    lookup = {gene: i for i, gene in enumerate(axis["genes"])}
    require(set(prediction_ids).issubset(lookup), "Frozen baseline contract violated")
    blocks = []
    with torch.inference_mode():
        for start in range(0, len(prediction_ids), dm.batch_size):
            ids = prediction_ids[start : start + dm.batch_size]
            inds = torch.zeros((len(ids), dm.n_genes), device="cuda")
            inds[torch.arange(len(ids), device="cuda"), [lookup[p] for p in ids]] = 1
            values, _, _ = harness(
                inds, torch.zeros((len(ids), dm.pert_covariates.shape[1]), device="cuda")
            )
            blocks.append(values.detach().cpu().numpy())
    values = np.concatenate(blocks)
    require(np.isfinite(values).all(), "Frozen baseline contract violated")
    predictions = pd.DataFrame(
        values[:, axis["measured"]],
        index=pd.Index(prediction_ids, name="pert"),
        columns=np.array(axis["genes"])[axis["measured"]],
    )
    predictions.to_parquet(out / "gene-predictions.pq")
    report = {
        "status": "complete",
        "protocol_sha256": sha(ROOT / "protocol.json"),
        "seed": seed,
        "split_seed": 1,
        "train_ids": splits["train"],
        "val_ids": splits["val"],
        "test_ids": protocol["candidate_ids"],
        "observed_test_responses_in_training_or_inference": False,
        "physical_gpu": gpu,
        "best_checkpoint": str(best.relative_to(ROOT)),
        "best_checkpoint_sha256": sha(best),
        "best_val_loss": float(checkpoint.best_model_score),
        "stopped_epoch": stopping.stopped_epoch,
        "last_epoch": trainer.current_epoch,
        "global_step": trainer.global_step,
        "gene_predictions_sha256": sha(out / "gene-predictions.pq"),
        "prediction_shape": list(predictions.shape),
        "elapsed_seconds": time.monotonic() - started,
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
        "operator_sha256": sha(Path(__file__)),
        "libraries": {
            k: importlib.metadata.version(k)
            for k in [
                "torch",
                "pytorch-lightning",
                "torch-geometric",
                "numpy",
                "pandas",
                "scipy",
                "scikit-learn",
                "scanpy",
            ]
        },
        "runtime_amendments": [
            "PyTorch 2.7.1 reused instead of upstream 2.2.0; exact runtime versions recorded.",
            "CSV logs replace external W&B upload; save_last and RNG state enable recovery.",
            (
                "Data loader retains TRAIN/VAL/control only; inference uses one-"
                "hot IDs without observed response targets."
            ),
            (
                "No default trainer.test or TEST loss; the isolated Hallmark "
                "grader runs after predictions are sealed."
            ),
        ],
    }
    save(out / "complete.json", report)
    save(
        out / "progress.json",
        {"stage": "training_and_gene_inference_complete", "updated_epoch": time.time()},
    )
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    launch(main, "presage_train")
