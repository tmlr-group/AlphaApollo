import argparse as ap
import os


def _effective_cpu_count() -> int:
    """Cgroup-aware CPU count on Linux; falls back to os.cpu_count() elsewhere.

    cell-eval's `MetricsEvaluator(num_threads=-1)` resolves through
    `mp.cpu_count()`, which ignores SLURM/Docker cgroup CPU limits and
    returns the host count. `numba.set_num_threads(N)` then raises when N
    exceeds the cgroup-allocated CPUs. `os.sched_getaffinity(0)` returns
    the cgroup-allowed set on Linux, which is what we want.
    """
    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0))
    return os.cpu_count() or 1


def add_arguments_predict(parser: ap.ArgumentParser):
    """
    CLI for evaluation using cell-eval metrics.
    """

    parser.add_argument(
        "--output-dir",
        type=str,
        required=True,
        help=(
            "Path to the output_dir containing the config.yaml file that was saved during training."
        ),
    )
    parser.add_argument(
        "--toml",
        type=str,
        default=None,
        help="Optional path to a TOML data config to use instead of the training config.",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="last.ckpt",
        help="Checkpoint filename. Default is 'last.ckpt'. Relative to the output directory.",
    )

    parser.add_argument(
        "--test-time-finetune",
        type=int,
        default=0,
        help=(
            "If >0, run test-time fine-tuning for the specified number of epochs "
            "on only control cells."
        ),
    )

    parser.add_argument(
        "--profile",
        type=str,
        default="full",
        choices=["full", "minimal", "de", "anndata"],
        help="run all metrics, minimal, only de metrics, or only output adatas",
    )

    parser.add_argument(
        "--predict-only",
        action="store_true",
        help="If set, only run prediction without evaluation metrics.",
    )

    parser.add_argument(
        "--skip-adatas",
        action="store_true",
        help="If set, skip writing AnnData (.h5ad) outputs and only run metrics/evaluation.",
    )

    parser.add_argument(
        "--shared-only",
        action="store_true",
        help=(
            "If set, restrict predictions/evaluation to perturbations shared "
            "between train and test (train ∩ test)."
        ),
    )

    parser.add_argument(
        "--eval-train-data",
        action="store_true",
        help="If set, evaluate the model on the training data rather than on the test data.",
    )

    parser.add_argument(
        "--pseudobulk",
        action="store_true",
        help=(
            "If set, aggregate predictions in a streaming fashion into running pseudobulks by "
            "(context, perturbation) before cell-eval."
        ),
    )

    parser.add_argument(
        "--write-batch-manifest",
        type=str,
        default=None,
        help=(
            "If set, write a FrozenStateBatchManifest v2 JSON recording the exact ordered "
            "target/control obs-name pairing consumed by the official test dataloader."
        ),
    )


def _write_batch_manifest(
    manifest_path,
    *,
    toml_path,
    var_dims,
    input_type,
    batches,
):
    import hashlib
    import json

    import tomllib

    if input_type not in {"X", "X_hvg"}:
        raise ValueError("batch manifest input_type must be X or X_hvg")
    if not batches:
        raise ValueError("batch manifest requires at least one observed dataloader batch")

    def _sha256_file(path):
        digest = hashlib.sha256()
        with open(path, "rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    def _compact_digest(items):
        encoded = json.dumps(items, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    source_path = None
    if toml_path:
        with open(toml_path, "rb") as handle:
            toml_data = tomllib.load(handle)
        dataset_paths = [
            value for value in toml_data.get("datasets", {}).values() if isinstance(value, str)
        ]
        if not dataset_paths:
            raise ValueError("--write-batch-manifest requires a [datasets] path in the TOML config")
        source_path = dataset_paths[0]

    gene_axis = var_dims.get("gene_names")
    if not isinstance(gene_axis, (list, tuple)) or not gene_axis:
        raise ValueError("--write-batch-manifest requires var_dims['gene_names']")

    pert_axis = []
    for batch in batches:
        name = batch["perturbation"]
        if name not in pert_axis:
            pert_axis.append(name)

    payload = {
        "schema_version": 2,
        "source_h5ad_sha256": (_sha256_file(source_path) if source_path else None),
        "perturbation_axis_digest": _compact_digest(pert_axis),
        "gene_axis_digest": _compact_digest([str(g) for g in gene_axis]),
        "input_type": input_type,
        "batches": batches,
    }
    with open(manifest_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, separators=(",", ":"))
        handle.write("\n")


def run_tx_predict(args: ap.ArgumentParser):

    import logging
    import os
    import sys

    import anndata
    import lightning.pytorch as pl
    import numpy as np
    import pandas as pd
    import torch
    import yaml

    # Cell-eval for metrics computation
    from cell_eval import MetricsEvaluator
    from cell_eval.utils import split_anndata_on_celltype
    from cell_load.data_modules import PerturbationDataModule
    from scipy import sparse as sp
    from tqdm import tqdm

    from ._utils import normalize_batch_labels

    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)

    torch.multiprocessing.set_sharing_strategy("file_system")

    if args.predict_only and args.skip_adatas:
        logger.warning(
            "Both --predict-only and --skip-adatas were set; "
            "no prediction artifacts will be written."
        )

    def run_test_time_finetune(model, dataloader, ft_epochs, control_pert, device):
        """
        Perform test-time fine-tuning on only control cells.
        """
        model.train()
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-5)

        logger.info(
            f"Starting test-time fine-tuning for {ft_epochs} epoch(s) on control cells only."
        )
        for epoch in range(ft_epochs):
            epoch_losses = []
            pbar = tqdm(dataloader, desc=f"Finetune epoch {epoch + 1}/{ft_epochs}", leave=True)
            for batch in pbar:
                # Check if this batch contains control cells
                first_pert = (
                    batch["pert_name"][0]
                    if isinstance(batch["pert_name"], list)
                    else batch["pert_name"][0].item()
                )
                if first_pert != control_pert:
                    continue

                # Move batch data to device
                batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}

                optimizer.zero_grad()
                loss = model.training_step(batch, batch_idx=0, padded=False)
                if loss is None:
                    continue
                loss.backward()
                optimizer.step()
                epoch_losses.append(loss.item())
                pbar.set_postfix(loss=f"{loss.item():.4f}")

            mean_loss = np.mean(epoch_losses) if epoch_losses else float("nan")
            logger.info(f"Finetune epoch {epoch + 1}/{ft_epochs}, mean loss: {mean_loss}")
        model.eval()

    def load_config(cfg_path: str) -> dict:
        """Load config from the YAML file that was dumped during training."""
        if not os.path.exists(cfg_path):
            raise FileNotFoundError(f"Could not find config file: {cfg_path}")
        with open(cfg_path) as f:
            cfg = yaml.safe_load(f)
        return cfg

    def clip_anndata_values(
        adata: anndata.AnnData, max_value: float, min_value: float = 0.0
    ) -> None:
        """Clip adata.X values in-place to keep cell-eval scale checks happy."""
        if sp.issparse(adata.X):
            # Clip only the stored data to keep sparsity intact.
            if adata.X.data.size:
                np.clip(adata.X.data, min_value, max_value, out=adata.X.data)
                if hasattr(adata.X, "eliminate_zeros"):
                    adata.X.eliminate_zeros()
        else:
            np.clip(adata.X, min_value, max_value, out=adata.X)

    def get_batch_labels(candidates, batch_size: int):
        batch_labels = None
        for candidate in candidates:
            batch_labels = normalize_batch_labels(candidate, batch_size)
            if batch_labels is not None:
                break
        if batch_labels is None:
            batch_labels = ["None"] * batch_size
        return batch_labels

    def resolve_context_labels(batch: dict, batch_size: int, fallback):
        dataset_labels = None
        for key in ("dataset_name", "dataset"):
            if key in batch and batch.get(key) is not None:
                dataset_labels = normalize_batch_labels(batch.get(key), batch_size)
                if dataset_labels is not None:
                    break
        context_labels = (
            normalize_batch_labels(fallback, batch_size) if fallback is not None else None
        )

        if dataset_labels is not None and context_labels is not None:
            combined = [
                f"{ds}.{ct}" for ds, ct in zip(dataset_labels, context_labels, strict=False)
            ]
            return combined, "dataset_name+cell_type"
        if context_labels is not None:
            return context_labels, "cell_type"
        return None, None

    def ensure_list(values, batch_size: int):
        if isinstance(values, list):
            return values
        if isinstance(values, tuple):
            return list(values)
        if isinstance(values, torch.Tensor):
            values = values.detach().cpu().numpy()
        if isinstance(values, np.ndarray):
            if values.ndim == 0:
                return [values.item()] * batch_size
            return values.tolist()
        return [values] * batch_size

    # 1. Load the config
    config_path = os.path.join(args.output_dir, "config.yaml")
    cfg = load_config(config_path)
    logger.info(f"Loaded config from {config_path}")

    if args.toml:
        data_section = cfg.get("data")
        if data_section is None or "kwargs" not in data_section:
            raise KeyError(
                "The loaded config does not contain data.kwargs, "
                "unable to override toml_config_path."
            )
        cfg["data"]["kwargs"]["toml_config_path"] = args.toml
        logger.info("Overriding data.kwargs.toml_config_path to %s", args.toml)

    # 2. Find run output directory & load data module
    run_output_dir = os.path.join(cfg["output_dir"], cfg["name"])
    data_module_path = os.path.join(run_output_dir, "data_module.torch")
    if not os.path.exists(data_module_path):
        raise FileNotFoundError(f"Could not find data module at {data_module_path}?")
    data_module = PerturbationDataModule.load_state(data_module_path)
    if args.toml:
        if not os.path.exists(args.toml):
            raise FileNotFoundError(f"Could not find TOML config file at {args.toml}")
        from cell_load.config import ExperimentConfig

        logger.info("Reloading data module configuration from %s", args.toml)
        data_module.toml_config_path = args.toml
        data_module.config = ExperimentConfig.from_toml(args.toml)
        data_module.config.validate()
        data_module.train_datasets = []
        data_module.val_datasets = []
        data_module.test_datasets = []
        data_module._setup_global_maps()
    data_module.setup(stage="test")
    logger.info("Loaded data module from %s", data_module_path)

    # Seed everything
    pl.seed_everything(cfg["training"]["train_seed"])

    # 3. Load the trained model
    checkpoint_dir = os.path.join(run_output_dir, "checkpoints")
    checkpoint_path = os.path.join(checkpoint_dir, args.checkpoint)
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(
            f"Could not find checkpoint at {checkpoint_path}.\n"
            "Specify a correct checkpoint filename with --checkpoint."
        )
    logger.info("Loading model from %s", checkpoint_path)

    # Determine model class and load
    model_class_name = cfg["model"]["name"]
    model_kwargs = cfg["model"]["kwargs"]

    # Import the correct model class
    if model_class_name.lower() == "embedsum":
        from ...tx.models.embed_sum import EmbedSumPerturbationModel

        ModelClass = EmbedSumPerturbationModel
    elif model_class_name.lower() == "old_neuralot":
        from ...tx.models.old_neural_ot import OldNeuralOTPerturbationModel

        ModelClass = OldNeuralOTPerturbationModel
    elif model_class_name.lower() in ["neuralot", "pertsets", "state"]:
        from ...tx.models.state_transition import StateTransitionPerturbationModel

        ModelClass = StateTransitionPerturbationModel

    elif model_class_name.lower() in ["globalsimplesum", "perturb_mean"]:
        from ...tx.models.perturb_mean import PerturbMeanPerturbationModel

        ModelClass = PerturbMeanPerturbationModel
    elif model_class_name.lower() in ["celltypemean", "context_mean"]:
        from ...tx.models.context_mean import ContextMeanPerturbationModel

        ModelClass = ContextMeanPerturbationModel
    elif model_class_name.lower() == "decoder_only":
        from ...tx.models.decoder_only import DecoderOnlyPerturbationModel

        ModelClass = DecoderOnlyPerturbationModel
    elif model_class_name.lower() == "pseudobulk":
        from ...tx.models.pseudobulk import PseudobulkPerturbationModel

        ModelClass = PseudobulkPerturbationModel
    else:
        raise ValueError(f"Unknown model class: {model_class_name}")

    var_dims = data_module.get_var_dims()
    model_init_kwargs = {
        "input_dim": var_dims["input_dim"],
        "hidden_dim": model_kwargs["hidden_dim"],
        "gene_dim": var_dims["gene_dim"],
        "hvg_dim": var_dims["hvg_dim"],
        "output_dim": var_dims["output_dim"],
        "pert_dim": var_dims["pert_dim"],
        **model_kwargs,
    }

    model = ModelClass.load_from_checkpoint(
        checkpoint_path, weights_only=False, **model_init_kwargs
    )
    model.eval()
    logger.info("Model loaded successfully.")

    # 4. Test-time fine-tuning if requested
    if args.test_time_finetune > 0:
        data_module.batch_size = 1
    if args.test_time_finetune > 0:
        control_pert = data_module.get_control_pert()
        if args.eval_train_data:
            test_loader = data_module.train_dataloader(test=True)
        else:
            test_loader = data_module.test_dataloader()

        run_test_time_finetune(
            model,
            test_loader,
            args.test_time_finetune,
            control_pert,
            device=next(model.parameters()).device,
        )
        logger.info("Test-time fine-tuning complete.")

    # 5. Run inference on test set
    data_module.setup(stage="test")
    if args.eval_train_data:
        test_loader = data_module.train_dataloader(test=True)
    else:
        test_loader = data_module.test_dataloader()

    if test_loader is None:
        logger.warning("No test dataloader found. Exiting.")
        sys.exit(0)

    num_cells = test_loader.batch_sampler.tot_num
    output_dim = var_dims["output_dim"]
    gene_dim = var_dims["gene_dim"]
    hvg_dim = var_dims["hvg_dim"]

    logger.info("Generating predictions on test set using manual loop...")
    device = next(model.parameters()).device

    cfg_batch_col = cfg.get("data", {}).get("kwargs", {}).get("batch_col", None)
    batch_obs_key = cfg_batch_col or data_module.batch_col
    if batch_obs_key is None:
        batch_obs_key = "batch"

    store_raw_expression = (
        data_module.embed_key is not None
        and data_module.embed_key != "X_hvg"
        and cfg["data"]["kwargs"]["output_space"] == "gene"
    ) or (data_module.embed_key is not None and cfg["data"]["kwargs"]["output_space"] == "all")

    if args.pseudobulk:
        logger.info("Pseudobulk enabled; aggregating running means by (context, perturbation).")

        if args.eval_train_data:
            results_dir = os.path.join(
                args.output_dir, "eval_train_" + os.path.basename(args.checkpoint)
            )
        else:
            results_dir = os.path.join(args.output_dir, "eval_" + os.path.basename(args.checkpoint))
        os.makedirs(results_dir, exist_ok=True)

        pseudo_x_dim = None
        if store_raw_expression:
            if cfg["data"]["kwargs"]["output_space"] == "gene":
                pseudo_x_dim = hvg_dim
            elif cfg["data"]["kwargs"]["output_space"] == "all":
                pseudo_x_dim = gene_dim
            else:
                raise ValueError(
                    "Unsupported output_space for pseudobulk: "
                    f"{cfg['data']['kwargs']['output_space']}"
                )

        pb_groups: dict[tuple[str, str], dict] = {}
        context_mode = None
        total_cells_seen = 0

        with torch.no_grad():
            for batch_idx, batch in enumerate(tqdm(test_loader, desc="Predicting", unit="batch")):
                batch = {
                    k: (v.to(device) if isinstance(v, torch.Tensor) else v)
                    for k, v in batch.items()
                }
                batch_preds = model.predict_step(batch, batch_idx, padded=False)

                batch_size = batch_preds["preds"].shape[0]
                total_cells_seen += batch_size

                batch_labels = get_batch_labels(
                    (
                        batch.get("batch_name"),
                        batch_preds.get("batch_name"),
                        batch_preds.get("batch"),
                    ),
                    batch_size,
                )

                pert_names = [str(x) for x in ensure_list(batch_preds.get("pert_name"), batch_size)]
                celltypes = [
                    str(x) for x in ensure_list(batch_preds.get("celltype_name"), batch_size)
                ]
                if len(pert_names) != batch_size or len(celltypes) != batch_size:
                    raise ValueError(
                        "Mismatch between batch size and pert/celltype metadata lengths."
                    )

                context_labels, detected_mode = resolve_context_labels(batch, batch_size, celltypes)
                if context_labels is None:
                    raise ValueError(
                        "pseudobulk requires dataset_name + cell_type (preferred) "
                        "or cell_type alone. "
                        f"Check data.kwargs.cell_type_key (current: {data_module.cell_type_key})."
                    )
                context_labels = [str(x) for x in context_labels]
                if context_mode is None:
                    context_mode = detected_mode
                    logger.info("Pseudobulk context source: %s", context_mode)
                elif detected_mode != context_mode:
                    raise ValueError(
                        "Inconsistent context source during prediction: "
                        f"saw '{detected_mode}' after '{context_mode}'."
                    )

                batch_pred_np = batch_preds["preds"].cpu().numpy().astype(np.float32)
                batch_real_np = batch_preds["pert_cell_emb"].cpu().numpy().astype(np.float32)

                batch_real_gene_np = None
                batch_gene_pred_np = None
                if store_raw_expression:
                    batch_real_gene_np = (
                        batch_preds["pert_cell_counts"].cpu().numpy().astype(np.float32)
                    )
                    batch_gene_pred_np = (
                        batch_preds["pert_cell_counts_preds"].cpu().numpy().astype(np.float32)
                    )

                group_to_indices: dict[tuple[str, str], list[int]] = {}
                for idx in range(batch_size):
                    key = (context_labels[idx], pert_names[idx])
                    group_to_indices.setdefault(key, []).append(idx)

                for (context_label, pert_name), idxs in group_to_indices.items():
                    idx_arr = np.asarray(idxs, dtype=np.int64)
                    first_idx = int(idx_arr[0])
                    current_celltype = celltypes[first_idx]
                    current_batch = str(batch_labels[first_idx])

                    entry = pb_groups.get((context_label, pert_name))
                    if entry is None:
                        entry = {
                            "context": context_label,
                            "pert_name": pert_name,
                            "celltype_name": current_celltype,
                            "batch_name": current_batch,
                            "count": 0,
                            "pred_sum": np.zeros(output_dim, dtype=np.float64),
                            "real_sum": np.zeros(output_dim, dtype=np.float64),
                            "x_hvg_sum": np.zeros(pseudo_x_dim, dtype=np.float64)
                            if store_raw_expression
                            else None,
                            "counts_pred_sum": (
                                np.zeros(pseudo_x_dim, dtype=np.float64)
                                if store_raw_expression
                                else None
                            ),
                        }
                        pb_groups[(context_label, pert_name)] = entry
                    elif entry["celltype_name"] != current_celltype:
                        raise ValueError(
                            "Inconsistent cell type for context/pert pair "
                            f"({context_label}, {pert_name}): "
                            f"saw '{current_celltype}' after '{entry['celltype_name']}'."
                        )

                    entry["count"] += int(idx_arr.size)
                    entry["pred_sum"] += batch_pred_np[idx_arr].sum(axis=0, dtype=np.float64)
                    entry["real_sum"] += batch_real_np[idx_arr].sum(axis=0, dtype=np.float64)
                    if store_raw_expression:
                        entry["x_hvg_sum"] += batch_real_gene_np[idx_arr].sum(
                            axis=0, dtype=np.float64
                        )
                        entry["counts_pred_sum"] += batch_gene_pred_np[idx_arr].sum(
                            axis=0, dtype=np.float64
                        )

        if len(pb_groups) == 0:
            logger.warning("No pseudobulk groups were generated. Exiting.")
            sys.exit(0)

        logger.info(
            "Built %d pseudobulk groups from %d cells.",
            len(pb_groups),
            total_cells_seen,
        )

        group_entries = list(pb_groups.values())
        group_entries.sort(
            key=lambda x: (str(x["celltype_name"]), str(x["context"]), str(x["pert_name"]))
        )
        n_groups = len(group_entries)

        pred_bulk = np.empty((n_groups, output_dim), dtype=np.float32)
        real_bulk = np.empty((n_groups, output_dim), dtype=np.float32)
        pred_x = (
            np.empty((n_groups, pseudo_x_dim), dtype=np.float32) if store_raw_expression else None
        )
        real_x = (
            np.empty((n_groups, pseudo_x_dim), dtype=np.float32) if store_raw_expression else None
        )

        reserved_obs_keys = {
            str(data_module.pert_col),
            str(data_module.cell_type_key),
            str(batch_obs_key),
        }
        if data_module.batch_col:
            reserved_obs_keys.add(str(data_module.batch_col))

        pseudobulk_context_key = "pseudobulk_context"
        while pseudobulk_context_key in reserved_obs_keys:
            pseudobulk_context_key = f"_{pseudobulk_context_key}"
        pseudobulk_n_cells_key = "pseudobulk_n_cells"
        while (
            pseudobulk_n_cells_key in reserved_obs_keys
            or pseudobulk_n_cells_key == pseudobulk_context_key
        ):
            pseudobulk_n_cells_key = f"_{pseudobulk_n_cells_key}"

        obs_dict = {
            data_module.pert_col: [],
            data_module.cell_type_key: [],
            batch_obs_key: [],
            pseudobulk_context_key: [],
            pseudobulk_n_cells_key: [],
        }
        if data_module.batch_col and data_module.batch_col != batch_obs_key:
            obs_dict[data_module.batch_col] = []

        for idx, entry in enumerate(group_entries):
            count = int(entry["count"])
            denom = float(count)
            pred_bulk[idx, :] = (entry["pred_sum"] / denom).astype(np.float32, copy=False)
            real_bulk[idx, :] = (entry["real_sum"] / denom).astype(np.float32, copy=False)
            if store_raw_expression:
                pred_x[idx, :] = (entry["counts_pred_sum"] / denom).astype(np.float32, copy=False)
                real_x[idx, :] = (entry["x_hvg_sum"] / denom).astype(np.float32, copy=False)

            obs_dict[data_module.pert_col].append(entry["pert_name"])
            obs_dict[data_module.cell_type_key].append(entry["celltype_name"])
            obs_dict[batch_obs_key].append(entry["batch_name"])
            obs_dict[pseudobulk_context_key].append(entry["context"])
            obs_dict[pseudobulk_n_cells_key].append(count)
            if data_module.batch_col and data_module.batch_col != batch_obs_key:
                obs_dict[data_module.batch_col].append(entry["batch_name"])

        obs = pd.DataFrame(obs_dict)
        if store_raw_expression:
            adata_pred = anndata.AnnData(X=pred_x, obs=obs)
            adata_real = anndata.AnnData(X=real_x, obs=obs)
            adata_pred.obsm[data_module.embed_key] = pred_bulk
            adata_real.obsm[data_module.embed_key] = real_bulk
        else:
            adata_pred = anndata.AnnData(X=pred_bulk, obs=obs)
            adata_real = anndata.AnnData(X=real_bulk, obs=obs)

        clip_anndata_values(adata_pred, max_value=14.0)
        clip_anndata_values(adata_real, max_value=14.0)
        logger.info("Clipped pseudobulk adata_pred and adata_real X values to [0.0, 14.0].")

        if args.shared_only:
            try:
                shared_perts = data_module.get_shared_perturbations()
                if len(shared_perts) == 0:
                    logger.warning(
                        "No shared perturbations between train and test; skipping filtering."
                    )
                else:
                    logger.info(
                        "Filtering pseudobulk rows to %d shared perturbations "
                        "present in train ∩ test.",
                        len(shared_perts),
                    )
                    mask = adata_pred.obs[data_module.pert_col].isin(shared_perts)
                    before_n = adata_pred.n_obs
                    adata_pred = adata_pred[mask].copy()
                    adata_real = adata_real[mask].copy()
                    logger.info(
                        "Filtered pseudobulk rows: %d -> %d (kept only seen perturbations)",
                        before_n,
                        adata_pred.n_obs,
                    )
            except Exception as e:
                logger.warning(
                    "Failed to filter by shared perturbations (%s). Proceeding without filter.",
                    str(e),
                )

        adata_pred_path = os.path.join(results_dir, "adata_pred.h5ad")
        adata_real_path = os.path.join(results_dir, "adata_real.h5ad")
        if args.skip_adatas:
            logger.info("Skipping AnnData writes (--skip-adatas).")
        else:
            adata_pred.write_h5ad(adata_pred_path)
            adata_real.write_h5ad(adata_real_path)
            logger.info(f"Saved adata_pred to {adata_pred_path}")
            logger.info(f"Saved adata_real to {adata_real_path}")

        if not args.predict_only:
            logger.info("Computing metrics using cell-eval...")
            control_pert = data_module.get_control_pert()
            ct_split_real = split_anndata_on_celltype(
                adata=adata_real, celltype_col=data_module.cell_type_key
            )
            ct_split_pred = split_anndata_on_celltype(
                adata=adata_pred, celltype_col=data_module.cell_type_key
            )

            assert len(ct_split_real) == len(ct_split_pred), (
                "Number of celltypes in real and pred anndata must match: "
                f"{len(ct_split_real)} != {len(ct_split_pred)}"
            )

            pdex_kwargs = dict(exp_post_agg=True, is_log1p=True)
            for ct in ct_split_real.keys():
                real_ct = ct_split_real[ct]
                pred_ct = ct_split_pred[ct]
                evaluator = MetricsEvaluator(
                    adata_pred=pred_ct,
                    adata_real=real_ct,
                    control_pert=control_pert,
                    pert_col=data_module.pert_col,
                    outdir=results_dir,
                    prefix=ct,
                    pdex_kwargs=pdex_kwargs,
                    num_threads=_effective_cpu_count(),
                )
                evaluator.compute(
                    profile=args.profile,
                    metric_configs={
                        "discrimination_score": {
                            "embed_key": data_module.embed_key,
                        }
                        if data_module.embed_key and data_module.embed_key != "X_hvg"
                        else {},
                        "pearson_edistance": {
                            "embed_key": data_module.embed_key,
                            "n_jobs": -1,  # set to all available cores
                        }
                        if data_module.embed_key and data_module.embed_key != "X_hvg"
                        else {
                            "n_jobs": -1,
                        },
                    }
                    if data_module.embed_key and data_module.embed_key != "X_hvg"
                    else {},
                    skip_metrics=["pearson_edistance", "clustering_agreement"],
                )
        return

    final_preds = np.empty((num_cells, output_dim), dtype=np.float32)
    final_reals = np.empty((num_cells, output_dim), dtype=np.float32)

    final_X_hvg = None
    final_pert_cell_counts_preds = None
    if store_raw_expression:
        # Preallocate matrices of shape (num_cells, gene_dim) for decoded predictions.
        if cfg["data"]["kwargs"]["output_space"] == "gene":
            final_X_hvg = np.empty((num_cells, hvg_dim), dtype=np.float32)
            final_pert_cell_counts_preds = np.empty((num_cells, hvg_dim), dtype=np.float32)
        if cfg["data"]["kwargs"]["output_space"] == "all":
            final_X_hvg = np.empty((num_cells, gene_dim), dtype=np.float32)
            final_pert_cell_counts_preds = np.empty((num_cells, gene_dim), dtype=np.float32)

    current_idx = 0

    # Initialize aggregation variables directly
    all_pert_names = []
    all_celltypes = []
    all_gem_groups = []
    all_pert_barcodes = []
    all_ctrl_barcodes = []
    manifest_batches = []
    manifest_input_type = "X" if data_module.embed_key is None else data_module.embed_key
    if args.write_batch_manifest and manifest_input_type not in {"X", "X_hvg"}:
        raise ValueError("--write-batch-manifest supports only X or X_hvg model inputs")

    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(test_loader, desc="Predicting", unit="batch")):
            # Move each tensor in the batch to the model's device
            batch = {
                k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()
            }

            # Get predictions
            batch_preds = model.predict_step(batch, batch_idx, padded=False)

            # Extract metadata and data directly from batch_preds
            # Handle pert_name
            if isinstance(batch_preds["pert_name"], list):
                all_pert_names.extend(batch_preds["pert_name"])
            else:
                all_pert_names.append(batch_preds["pert_name"])

            if "pert_cell_barcode" in batch_preds:
                if isinstance(batch_preds["pert_cell_barcode"], list):
                    all_pert_barcodes.extend(batch_preds["pert_cell_barcode"])
                    all_ctrl_barcodes.extend(batch_preds["ctrl_cell_barcode"])
                else:
                    all_pert_barcodes.append(batch_preds["pert_cell_barcode"])
                    all_ctrl_barcodes.append(batch_preds["ctrl_cell_barcode"])

            # Handle celltype_name
            if isinstance(batch_preds["celltype_name"], list):
                all_celltypes.extend(batch_preds["celltype_name"])
            else:
                all_celltypes.append(batch_preds["celltype_name"])

            batch_size = batch_preds["preds"].shape[0]
            if args.write_batch_manifest:

                def _ordered_strings(key, observed_batch=batch):
                    values = observed_batch.get(key)
                    if values is None:
                        raise ValueError(
                            f"--write-batch-manifest requires {key} in the actual dataloader batch"
                        )
                    if torch.is_tensor(values):
                        values = values.detach().cpu().tolist()
                    elif isinstance(values, np.ndarray):
                        values = values.tolist()
                    elif not isinstance(values, (list, tuple)):
                        values = [values]
                    return [
                        str(value.item() if torch.is_tensor(value) else value) for value in values
                    ]

                pert_names = _ordered_strings("pert_name")
                target_names = _ordered_strings("pert_cell_barcode")
                control_names = _ordered_strings("ctrl_cell_barcode")
                batch_values = batch.get("batch")
                if batch_values is None:
                    raise ValueError(
                        "--write-batch-manifest requires batch in the actual dataloader batch"
                    )
                if not torch.is_tensor(batch_values):
                    batch_values = torch.as_tensor(batch_values)
                if batch_values.ndim > 1:
                    batch_values = batch_values.argmax(dim=-1)
                batch_indices = [int(value) for value in batch_values.detach().cpu().tolist()]
                if not (
                    len(pert_names)
                    == len(target_names)
                    == len(control_names)
                    == len(batch_indices)
                    == batch_size
                ):
                    raise ValueError(
                        "manifest metadata cardinality does not match the dataloader batch"
                    )
                if len(set(pert_names)) != 1:
                    raise ValueError("manifest recording requires homogeneous perturbation batches")
                cell_set_len = int(getattr(model, "cell_sentence_len", batch_size))
                if cell_set_len <= 0 or batch_size > cell_set_len:
                    raise ValueError("dataloader batch exceeds the model cell_set_len")
                manifest_batches.append(
                    {
                        "batch_index": batch_idx,
                        "perturbation": pert_names[0],
                        "target_obs_names": target_names,
                        "control_obs_names": control_names,
                        "batch_indices": batch_indices,
                        "cell_set_len": cell_set_len,
                        "input_type": manifest_input_type,
                    }
                )

            # Handle gem_group - prefer human-readable batch names when available
            batch_labels = get_batch_labels(
                (
                    batch.get("batch_name"),
                    batch_preds.get("batch_name"),
                    batch_preds.get("batch"),
                ),
                batch_size,
            )
            all_gem_groups.extend(batch_labels)

            batch_pred_np = batch_preds["preds"].cpu().numpy().astype(np.float32)
            batch_real_np = batch_preds["pert_cell_emb"].cpu().numpy().astype(np.float32)
            final_preds[current_idx : current_idx + batch_size, :] = batch_pred_np
            final_reals[current_idx : current_idx + batch_size, :] = batch_real_np
            current_idx += batch_size

            # Handle X_hvg for HVG space ground truth
            if final_X_hvg is not None:
                batch_real_gene_np = (
                    batch_preds["pert_cell_counts"].cpu().numpy().astype(np.float32)
                )
                final_X_hvg[current_idx - batch_size : current_idx, :] = batch_real_gene_np

            # Handle decoded gene predictions if available
            if final_pert_cell_counts_preds is not None:
                batch_gene_pred_np = (
                    batch_preds["pert_cell_counts_preds"].cpu().numpy().astype(np.float32)
                )
                final_pert_cell_counts_preds[current_idx - batch_size : current_idx, :] = (
                    batch_gene_pred_np
                )

    if args.write_batch_manifest:
        _write_batch_manifest(
            args.write_batch_manifest,
            toml_path=args.toml,
            var_dims=var_dims,
            input_type=manifest_input_type,
            batches=manifest_batches,
        )

    logger.info("Creating anndatas from predictions from manual loop...")

    # Build pandas DataFrame for obs and var
    print(batch_obs_key)
    df_dict = {
        data_module.pert_col: all_pert_names,
        data_module.cell_type_key: all_celltypes,
        batch_obs_key: all_gem_groups,
    }
    if data_module.batch_col and data_module.batch_col != batch_obs_key:
        print("\t\t STORING BATCH")
        df_dict[data_module.batch_col] = all_gem_groups

    if len(all_pert_barcodes) > 0:
        df_dict["pert_cell_barcode"] = all_pert_barcodes
        df_dict["ctrl_cell_barcode"] = all_ctrl_barcodes

    obs = pd.DataFrame(df_dict)

    gene_names = var_dims["gene_names"]
    var = pd.DataFrame({"gene_names": gene_names}, index=[str(name) for name in gene_names])

    if final_X_hvg is not None:
        # Create adata for predictions - using the decoded gene expression values
        adata_pred = anndata.AnnData(X=final_pert_cell_counts_preds, obs=obs, var=var)
        # Create adata for real - using the true gene expression values
        adata_real = anndata.AnnData(X=final_X_hvg, obs=obs, var=var)

        # add the embedding predictions
        adata_pred.obsm[data_module.embed_key] = final_preds
        adata_real.obsm[data_module.embed_key] = final_reals
        logger.info(f"Added predicted embeddings to adata.obsm['{data_module.embed_key}']")
    else:
        # Create adata for predictions - model was trained on gene expression space already
        if len(var) != final_preds.shape[1]:
            raise ValueError("ordered gene identity does not match native prediction width")
        adata_pred = anndata.AnnData(X=final_preds, obs=obs, var=var)
        # Create adata for real - using the true gene expression values
        adata_real = anndata.AnnData(X=final_reals, obs=obs, var=var)

    # Clip extreme values to keep cell-eval log1p checks happy.
    clip_anndata_values(adata_pred, max_value=14.0)
    clip_anndata_values(adata_real, max_value=14.0)
    logger.info("Clipped adata_pred and adata_real X values to [0.0, 14.0] before evaluation.")

    # Optionally filter to perturbations seen in at least one training context
    if args.shared_only:
        try:
            shared_perts = data_module.get_shared_perturbations()
            if len(shared_perts) == 0:
                logger.warning(
                    "No shared perturbations between train and test; skipping filtering."
                )
            else:
                logger.info(
                    "Filtering to %d shared perturbations present in train ∩ test.",
                    len(shared_perts),
                )
                mask = adata_pred.obs[data_module.pert_col].isin(shared_perts)
                before_n = adata_pred.n_obs
                adata_pred = adata_pred[mask].copy()
                adata_real = adata_real[mask].copy()
                logger.info(
                    "Filtered cells: %d -> %d (kept only seen perturbations)",
                    before_n,
                    adata_pred.n_obs,
                )
        except Exception as e:
            logger.warning(
                "Failed to filter by shared perturbations (%s). Proceeding without filter.",
                str(e),
            )

    # Save the AnnData objects
    if args.eval_train_data:
        results_dir = os.path.join(
            args.output_dir, "eval_train_" + os.path.basename(args.checkpoint)
        )
    else:
        results_dir = os.path.join(args.output_dir, "eval_" + os.path.basename(args.checkpoint))
    os.makedirs(results_dir, exist_ok=True)
    adata_pred_path = os.path.join(results_dir, "adata_pred.h5ad")
    adata_real_path = os.path.join(results_dir, "adata_real.h5ad")

    if args.skip_adatas:
        logger.info("Skipping AnnData writes (--skip-adatas).")
    else:
        adata_pred.write_h5ad(adata_pred_path)
        adata_real.write_h5ad(adata_real_path)

        logger.info(f"Saved adata_pred to {adata_pred_path}")
        logger.info(f"Saved adata_real to {adata_real_path}")

    if not args.predict_only:
        # 6. Compute metrics using cell-eval
        logger.info("Computing metrics using cell-eval...")

        control_pert = data_module.get_control_pert()

        ct_split_real = split_anndata_on_celltype(
            adata=adata_real, celltype_col=data_module.cell_type_key
        )
        ct_split_pred = split_anndata_on_celltype(
            adata=adata_pred, celltype_col=data_module.cell_type_key
        )

        assert len(ct_split_real) == len(ct_split_pred), (
            "Number of celltypes in real and pred anndata must match: "
            f"{len(ct_split_real)} != {len(ct_split_pred)}"
        )

        pdex_kwargs = dict(exp_post_agg=True, is_log1p=True)

        for ct in ct_split_real.keys():
            real_ct = ct_split_real[ct]
            pred_ct = ct_split_pred[ct]

            evaluator = MetricsEvaluator(
                adata_pred=pred_ct,
                adata_real=real_ct,
                control_pert=control_pert,
                pert_col=data_module.pert_col,
                outdir=results_dir,
                prefix=ct,
                pdex_kwargs=pdex_kwargs,
                num_threads=_effective_cpu_count(),
            )

            evaluator.compute(
                profile=args.profile,
                metric_configs={
                    "discrimination_score": {
                        "embed_key": data_module.embed_key,
                    }
                    if data_module.embed_key and data_module.embed_key != "X_hvg"
                    else {},
                    "pearson_edistance": {
                        "embed_key": data_module.embed_key,
                        "n_jobs": -1,  # set to all available cores
                    }
                    if data_module.embed_key and data_module.embed_key != "X_hvg"
                    else {
                        "n_jobs": -1,
                    },
                }
                if data_module.embed_key and data_module.embed_key != "X_hvg"
                else {},
                skip_metrics=["pearson_edistance", "clustering_agreement"],
            )
