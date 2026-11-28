import argparse

import pandas as pd


def add_arguments_infer(parser: argparse.ArgumentParser):
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=False,
        help=(
            "Path to model checkpoint (.ckpt). If not provided, "
            "defaults to model_dir/checkpoints/final.ckpt"
        ),
    )
    parser.add_argument(
        "--adata", type=str, required=True, help="Path to input AnnData file (.h5ad)"
    )
    parser.add_argument(
        "--embed-key",
        type=str,
        default=None,
        help=(
            "Key in adata.obsm for input features (if None, uses adata.X). "
            "If provided, .X will be left untouched in the output file."
        ),
    )
    parser.add_argument(
        "--pert-col",
        type=str,
        default="drugname_drugconc",
        help="Column in adata.obs for perturbation labels",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Path to output file (.h5ad or .npy). Defaults to <input>_simulated.h5ad",
    )
    parser.add_argument(
        "--model-dir",
        type=str,
        required=True,
        help=(
            "Path to the training run directory. Must contain config.yaml, var_dims.pkl, "
            "pert_onehot_map.pt, and "
            "batch_onehot_map.torch (legacy batch_onehot_map.pkl is also supported). "
            "cell_type_onehot_map.torch is optional "
            "(legacy cell_type_onehot_map.pkl is also supported)."
        ),
    )
    parser.add_argument(
        "--celltype-col",
        type=str,
        default=None,
        help="Column in adata.obs to group by (defaults to auto-detected cell type column).",
    )
    parser.add_argument(
        "--celltypes",
        type=str,
        default=None,
        help="Comma-separated list of cell types to include (optional).",
    )
    parser.add_argument(
        "--batch-col",
        type=str,
        default=None,
        help=(
            "Batch column name in adata.obs. If omitted, "
            "tries config['data']['kwargs']['batch_col'] then common fallbacks."
        ),
    )
    parser.add_argument(
        "--control-pert",
        type=str,
        default=None,
        help=(
            "Override the control perturbation label. If omitted, read from config; "
            "for 'drugname_drugconc', defaults to \"[('DMSO_TF', 0.0, 'uM')]\"."
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for control sampling (default: 42)",
    )
    parser.add_argument(
        "--max-set-len",
        type=int,
        default=None,
        help=(
            "Maximum set length per forward pass. "
            "If omitted, uses the model's trained cell_set_len."
        ),
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Reduce logging verbosity.",
    )
    parser.add_argument(
        "--tsv",
        type=str,
        default=None,
        help=(
            "Path to TSV file with columns 'perturbation' and 'num_cells' to pad the adata "
            "with additional perturbation cells copied from random controls."
        ),
    )
    parser.add_argument(
        "--all-perts",
        action="store_true",
        help=(
            "If set, add virtual copies of control cells for every perturbation "
            "in the saved one-hot map so all perturbations are simulated."
        ),
    )
    parser.add_argument(
        "--virtual-cells-per-pert",
        type=int,
        default=None,
        help=(
            "When using --all-perts, limit the number of control cells cloned for each "
            "virtual perturbation to this many (default: use all available controls)."
        ),
    )
    parser.add_argument(
        "--min-cells",
        type=int,
        default=None,
        help=(
            "Ensure each perturbation has at least this many cells "
            "by padding with virtual controls (if needed)."
        ),
    )
    parser.add_argument(
        "--max-cells",
        type=int,
        default=None,
        help=(
            "Upper bound on cells per perturbation after padding; "
            "subsamples excess cells if necessary."
        ),
    )

    parser.add_argument(
        "--batch-manifest",
        type=str,
        default=None,
        help=(
            "Path to a FrozenStateBatchManifest v2 JSON. When set, infer consumes the exact "
            "ordered target/control pairing and does not sample controls."
        ),
    )


def _load_batch_manifest(path):
    import hashlib
    import json

    with open(path, encoding="utf-8") as handle:
        manifest = json.load(handle)
    if not isinstance(manifest, dict) or manifest.get("schema_version") != 2:
        raise ValueError("batch manifest must be a FrozenStateBatchManifest v2 object")
    for field in (
        "source_h5ad_sha256",
        "perturbation_axis_digest",
        "gene_axis_digest",
        "input_type",
        "batches",
    ):
        if field not in manifest:
            raise ValueError(f"batch manifest is missing field {field!r}")
    if manifest["input_type"] not in {"X", "X_hvg"}:
        raise ValueError("batch manifest input_type must be X or X_hvg")
    if not isinstance(manifest["batches"], list) or not manifest["batches"]:
        raise ValueError("batch manifest must contain at least one batch")

    target_to_control = {}
    seen_targets = set()
    pert_axis = []
    batches = []
    for expected_index, batch in enumerate(manifest["batches"]):
        if set(batch) != {
            "batch_index",
            "perturbation",
            "target_obs_names",
            "control_obs_names",
            "batch_indices",
            "cell_set_len",
            "input_type",
        }:
            raise ValueError("batch manifest batch has an invalid shape")
        targets = batch["target_obs_names"]
        controls = batch["control_obs_names"]
        batch_indices = batch["batch_indices"]
        if (
            not isinstance(targets, list)
            or not isinstance(controls, list)
            or not targets
            or len(targets) != len(controls)
            or not isinstance(batch_indices, list)
            or len(batch_indices) != len(targets)
        ):
            raise ValueError(
                "batch manifest target/control arrays must be non-empty and equal length"
            )
        if any(
            isinstance(value, bool) or not isinstance(value, int) or value < 0
            for value in batch_indices
        ):
            raise ValueError("batch manifest batch_indices must be non-negative integers")
        if batch["batch_index"] != expected_index:
            raise ValueError("batch manifest indices must be contiguous and ordered")
        if (
            isinstance(batch["cell_set_len"], bool)
            or not isinstance(batch["cell_set_len"], int)
            or batch["cell_set_len"] <= 0
            or len(targets) > batch["cell_set_len"]
        ):
            raise ValueError("batch manifest cell_set_len is invalid")
        if batch["input_type"] != manifest["input_type"]:
            raise ValueError("batch manifest input_type must be identical for every batch")
        for target, control in zip(targets, controls, strict=False):
            if target in seen_targets:
                raise ValueError("batch manifest contains a duplicate target obs name")
            seen_targets.add(target)
            target_to_control[target] = control
        if batch["perturbation"] not in pert_axis:
            pert_axis.append(batch["perturbation"])
        batches.append(
            {
                "perturbation": batch["perturbation"],
                "target_obs_names": [str(x) for x in targets],
                "control_obs_names": [str(x) for x in controls],
                "batch_indices": batch_indices,
                "batch_index": batch["batch_index"],
                "cell_set_len": batch["cell_set_len"],
                "input_type": batch["input_type"],
            }
        )

    encoded_axis = json.dumps(pert_axis, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    if hashlib.sha256(encoded_axis).hexdigest() != manifest["perturbation_axis_digest"]:
        raise ValueError("batch manifest perturbation_axis_digest is inconsistent with batches")

    return {
        "source_h5ad_sha256": manifest["source_h5ad_sha256"],
        "perturbation_axis_digest": manifest["perturbation_axis_digest"],
        "gene_axis_digest": manifest["gene_axis_digest"],
        "input_type": manifest["input_type"],
        "target_to_control": target_to_control,
        "pert_axis": pert_axis,
        "batches": batches,
    }


def run_tx_infer(args: argparse.Namespace):

    import os
    import pickle
    import warnings

    import lightning.pytorch as pl
    import numpy as np
    import scanpy as sc
    import torch
    import yaml
    from tqdm import tqdm

    from ...tx.models.state_transition import StateTransitionPerturbationModel

    # -----------------------
    # Helpers
    # -----------------------
    def load_config(cfg_path: str) -> dict:
        if not os.path.exists(cfg_path):
            raise FileNotFoundError(f"Could not find config file: {cfg_path}")
        with open(cfg_path) as f:
            return yaml.safe_load(f)

    def to_dense(mat):
        """Return a dense numpy array for a variety of AnnData .X backends."""
        try:
            import scipy.sparse as sp

            if sp.issparse(mat):
                return mat.toarray()
        except Exception:
            pass
        return np.asarray(mat)

    def clip_array(arr, min_value: float = 0.0, max_value: float = 14.0) -> None:
        """Clip array values in-place for stability in gene-space outputs."""
        if arr is None:
            return
        np.clip(arr, min_value, max_value, out=arr)

    def pick_first_present(d: "sc.AnnData", candidates: list[str]) -> str | None:
        for c in candidates:
            if c in d.obs:
                return c
        return None

    def argmax_index_from_any(v, expected_dim: int | None) -> int | None:
        """
        Convert a saved mapping value (one-hot tensor, numpy array, or int) to an index.
        """
        if v is None:
            return None
        try:
            if torch.is_tensor(v):
                if v.ndim == 1:
                    return int(torch.argmax(v).item())
                else:
                    return None
        except Exception:
            pass
        try:
            import numpy as _np

            if isinstance(v, _np.ndarray):
                if v.ndim == 1:
                    return int(v.argmax())
                else:
                    return None
        except Exception:
            pass
        if isinstance(v, (int, np.integer)):
            return int(v)
        return None

    def load_onehot_map(model_dir: str, basename: str):
        candidates = [
            f"{basename}.torch",
            f"{basename}.pt",
            f"{basename}.pkl",
        ]
        resolved_paths = [os.path.join(model_dir, name) for name in candidates]
        for path in resolved_paths:
            if not os.path.exists(path):
                continue
            if path.endswith(".pkl"):
                with open(path, "rb") as f:
                    mapping = pickle.load(f)
            else:
                mapping = torch.load(path, map_location="cpu", weights_only=False)
            if not isinstance(mapping, dict):
                raise TypeError(f"Expected dict in {path}, got {type(mapping).__name__}")
            return mapping, path, resolved_paths
        return None, None, resolved_paths

    def prepare_batch(
        ctrl_basal_np: np.ndarray,
        pert_onehots: torch.Tensor,
        batch_indices: torch.Tensor | None,
        pert_names: list[str],
        device: torch.device,
    ) -> dict[str, torch.Tensor | list[str]]:
        """
        Construct a model batch with variable-length sentence (B=1, S=T, ...).
        IMPORTANT: All tokens in this batch share the same perturbation.
        """
        X_batch = torch.tensor(ctrl_basal_np, dtype=torch.float32, device=device)  # [T, E_in]
        batch = {
            "ctrl_cell_emb": X_batch,
            "pert_emb": pert_onehots.to(device),  # [T, pert_dim] (same row repeated)
            "pert_name": pert_names,  # list[str], all identical
        }
        if batch_indices is not None:
            batch["batch"] = batch_indices.to(device)  # [T]
        return batch

    def pad_adata_with_tsv(
        adata: "sc.AnnData",
        tsv_path: str,
        pert_col: str,
        control_pert: str,
        rng: np.random.RandomState,
        quiet: bool = False,
    ) -> "sc.AnnData":
        """
        Pad AnnData with additional perturbation cells by copying random control cells
        and updating their perturbation labels according to the TSV specification.

        Args:
            adata: Input AnnData object
            tsv_path: Path to TSV file with 'perturbation' and 'num_cells' columns
            pert_col: Name of perturbation column in adata.obs
            control_pert: Label for control perturbation
            rng: Random number generator for sampling
            quiet: Whether to suppress logging

        Returns:
            AnnData object with padded cells
        """
        # Load TSV file
        if not os.path.exists(tsv_path):
            raise FileNotFoundError(f"TSV file not found: {tsv_path}")

        try:
            tsv_df = pd.read_csv(tsv_path, sep="\t")
        except Exception as e:
            raise ValueError(f"Error reading TSV file {tsv_path}: {e}") from e

        # Validate TSV format
        required_cols = ["perturbation", "num_cells"]
        missing_cols = [col for col in required_cols if col not in tsv_df.columns]
        if missing_cols:
            raise ValueError(
                f"TSV file missing required columns: {missing_cols}. "
                f"Found columns: {list(tsv_df.columns)}"
            )

        # Find control cells
        ctl_mask = adata.obs[pert_col].astype(str) == str(control_pert)
        control_indices = np.where(ctl_mask)[0]

        if len(control_indices) == 0:
            raise ValueError(
                f"No control cells found with perturbation '{control_pert}' in column '{pert_col}'"
            )

        if not quiet:
            print(f"Found {len(control_indices)} control cells for padding")

        # Collect cells to add
        new_cells_data = []
        total_to_add = 0

        for _, row in tsv_df.iterrows():
            pert_name = str(row["perturbation"])
            num_cells = int(row["num_cells"])
            total_to_add += num_cells

            if num_cells <= 0:
                continue

            # Sample control cells with replacement
            sampled_indices = rng.choice(control_indices, size=num_cells, replace=True)

            for idx in sampled_indices:
                new_cells_data.append({"original_index": idx, "new_perturbation": pert_name})

        if len(new_cells_data) == 0:
            if not quiet:
                print("No cells to add from TSV file")
            return adata

        if not quiet:
            print(f"Adding {total_to_add} cells from TSV specification")

        # Create new AnnData with padded cells
        original_n_obs = adata.n_obs
        new_n_obs = original_n_obs + len(new_cells_data)

        # Copy X data
        if hasattr(adata.X, "toarray"):  # sparse matrix
            new_X = np.vstack(
                [
                    adata.X.toarray(),
                    adata.X[
                        np.array([cell["original_index"] for cell in new_cells_data])
                    ].toarray(),
                ]
            )
        else:  # dense matrix
            new_X = np.vstack(
                [adata.X, adata.X[np.array([cell["original_index"] for cell in new_cells_data])]]
            )

        # Copy obs data
        # Preserve TSV order and RNG draws while expanding metadata once. Repeated
        # DataFrame.loc insertion makes large candidate lists quadratic in rows.
        sampled_rows = np.array([cell["original_index"] for cell in new_cells_data])
        extra_obs = adata.obs.iloc[sampled_rows].copy()
        extra_obs[pert_col] = [cell["new_perturbation"] for cell in new_cells_data]
        extra_obs.index = pd.Index(range(original_n_obs, new_n_obs))
        new_obs = pd.concat([adata.obs, extra_obs])

        # Copy obsm data
        new_obsm = {}
        for key, matrix in adata.obsm.items():
            padded_matrix = np.vstack(
                [matrix, matrix[np.array([cell["original_index"] for cell in new_cells_data])]]
            )
            new_obsm[key] = padded_matrix

        # Copy varm, uns, var (unchanged)
        new_varm = adata.varm.copy()
        new_uns = adata.uns.copy()
        new_var = adata.var.copy()

        # Create new AnnData object
        import scanpy as sc

        new_adata = sc.AnnData(
            X=new_X, obs=new_obs, var=new_var, obsm=new_obsm, varm=new_varm, uns=new_uns
        )

        if not quiet:
            print(f"Padded AnnData: {original_n_obs} -> {new_n_obs} cells")

        return new_adata

    # -----------------------
    # Logging
    # -----------------------
    if not args.quiet:
        print("==> STATE: tx infer (virtual experiment)")

    # -----------------------
    # 1) Load config + dims + mappings
    # -----------------------
    config_path = os.path.join(args.model_dir, "config.yaml")
    cfg = load_config(config_path)
    if not args.quiet:
        print(f"Loaded config: {config_path}")

    # control_pert
    control_pert = args.control_pert
    if control_pert is None:
        try:
            control_pert = cfg["data"]["kwargs"]["control_pert"]
        except Exception:
            control_pert = None
    if control_pert is None and args.pert_col == "drugname_drugconc":
        control_pert = "[('DMSO_TF', 0.0, 'uM')]"
    if control_pert is None:
        control_pert = "non-targeting"
    if not args.quiet:
        print(f"Control perturbation: {control_pert}")
    control_pert_str = str(control_pert)

    # choose cell type column
    if args.celltype_col is None:
        ct_from_cfg = None
        try:
            ct_from_cfg = cfg["data"]["kwargs"].get("cell_type_key", None)
        except Exception:
            pass
        guess = pick_first_present(
            sc.read_h5ad(args.adata),
            candidates=[ct_from_cfg, "cell_type", "celltype", "cellType", "ctype", "celltype_col"]
            if ct_from_cfg
            else ["cell_type", "celltype", "cellType", "ctype", "celltype_col"],
        )
        args.celltype_col = guess
    if not args.quiet:
        print(
            "Grouping by cell type column: "
            f"{args.celltype_col if args.celltype_col else '(not found; no grouping)'}"
        )

    # choose batch column
    if args.batch_col is None:
        try:
            args.batch_col = cfg["data"]["kwargs"].get("batch_col", None)
        except Exception:
            args.batch_col = None

    # dimensionalities
    var_dims_path = os.path.join(args.model_dir, "var_dims.pkl")
    if not os.path.exists(var_dims_path):
        raise FileNotFoundError(f"Missing var_dims.pkl at {var_dims_path}")
    with open(var_dims_path, "rb") as f:
        var_dims = pickle.load(f)

    pert_dim = var_dims.get("pert_dim")
    batch_dim = var_dims.get("batch_dim", None)

    # mappings
    pert_onehot_map_path = os.path.join(args.model_dir, "pert_onehot_map.pt")
    if not os.path.exists(pert_onehot_map_path):
        raise FileNotFoundError(f"Missing pert_onehot_map.pt at {pert_onehot_map_path}")
    pert_onehot_map: dict[str, torch.Tensor] = torch.load(pert_onehot_map_path, weights_only=False)
    pert_name_lookup: dict[str, object] = {str(k): k for k in pert_onehot_map.keys()}
    pert_names_in_map: list[str] = list(pert_name_lookup.keys())

    batch_onehot_map, loaded_batch_onehot_map_path, batch_onehot_map_candidates = load_onehot_map(
        args.model_dir, "batch_onehot_map"
    )
    if loaded_batch_onehot_map_path is not None and not args.quiet:
        print(f"Loaded batch one-hot map from: {loaded_batch_onehot_map_path}")
    cell_type_onehot_map, loaded_cell_type_onehot_map_path, _ = load_onehot_map(
        args.model_dir, "cell_type_onehot_map"
    )
    if loaded_cell_type_onehot_map_path is not None and not args.quiet:
        print(f"Loaded cell type one-hot map from: {loaded_cell_type_onehot_map_path}")

    # -----------------------
    # 2) Load model
    # -----------------------
    if args.checkpoint is not None:
        checkpoint_path = args.checkpoint
    else:
        checkpoint_path = os.path.join(args.model_dir, "checkpoints", "final.ckpt")
        if not args.quiet:
            print(f"No --checkpoint given, using {checkpoint_path}")

    pl.seed_everything(cfg["training"]["train_seed"])
    model_kwargs = cfg["model"]["kwargs"]
    model_init_kwargs = {
        "input_dim": var_dims["input_dim"],
        "hidden_dim": model_kwargs["hidden_dim"],
        "gene_dim": var_dims["gene_dim"],
        "hvg_dim": var_dims["hvg_dim"],
        "output_dim": var_dims["output_dim"],
        "pert_dim": var_dims["pert_dim"],
        **model_kwargs,
    }
    model = StateTransitionPerturbationModel.load_from_checkpoint(
        checkpoint_path,
        weights_only=False,
        **model_init_kwargs,
    )
    model.eval()
    device = next(model.parameters()).device
    cell_set_len = (
        args.max_set_len
        if args.max_set_len is not None
        else getattr(model, "cell_sentence_len", 256)
    )
    uses_batch_encoder = getattr(model, "batch_encoder", None) is not None
    output_space = getattr(
        model, "output_space", cfg.get("data", {}).get("kwargs", {}).get("output_space", "gene")
    )

    if not args.quiet:
        print(f"Model device: {device}")
        print(f"Model cell_set_len (max sequence length): {cell_set_len}")
        print(f"Model uses batch encoder: {bool(uses_batch_encoder)}")
        print(f"Model output space: {output_space}")

    # -----------------------
    # 3) Load AnnData
    # -----------------------
    adata = sc.read_h5ad(args.adata)

    use_manifest = False
    manifest_batches = []
    obs_name_to_row = {}
    if args.batch_manifest:
        if args.tsv or args.all_perts or args.min_cells is not None or args.max_cells is not None:
            raise ValueError(
                "--batch-manifest cannot be combined with --tsv/--all-perts/--min-cells/--max-cells"
            )
        import hashlib as _hashlib
        import json as _json

        _source_sha = _hashlib.sha256()
        with open(args.adata, "rb") as _handle:
            for _chunk in iter(lambda: _handle.read(1024 * 1024), b""):
                _source_sha.update(_chunk)
        _manifest = _load_batch_manifest(args.batch_manifest)
        if _manifest["source_h5ad_sha256"] != _source_sha.hexdigest():
            raise ValueError("batch manifest source_h5ad_sha256 does not match the input --adata")
        manifest_embed_key = None if _manifest["input_type"] == "X" else "X_hvg"
        if args.embed_key is not None and args.embed_key != manifest_embed_key:
            raise ValueError("--embed-key does not match the frozen batch manifest input_type")
        args.embed_key = manifest_embed_key
        _gene_names = [str(name) for name in adata.var_names]
        _gene_axis_encoded = _json.dumps(
            _gene_names, separators=(",", ":"), ensure_ascii=False
        ).encode("utf-8")
        if _manifest["gene_axis_digest"] != _hashlib.sha256(_gene_axis_encoded).hexdigest():
            raise ValueError("batch manifest gene_axis_digest does not match ordered var_names")
        obs_names = [str(name) for name in adata.obs_names]
        if len(obs_names) != len(set(obs_names)):
            raise ValueError("input AnnData has duplicate obs names")
        obs_name_to_row = {name: idx for idx, name in enumerate(obs_names)}
        missing_targets = [
            name for name in _manifest["target_to_control"] if name not in obs_name_to_row
        ]
        if missing_targets:
            raise ValueError(
                f"batch manifest references missing target obs names: {missing_targets[:5]!r}"
            )
        missing_controls = [
            name
            for name in set(_manifest["target_to_control"].values())
            if name not in obs_name_to_row
        ]
        if missing_controls:
            raise ValueError(
                f"batch manifest references missing control obs names: {missing_controls[:5]!r}"
            )
        manifest_batches = _manifest["batches"]
        use_manifest = True

    # optional TSV padding mode - pad with additional perturbation cells
    if args.tsv:
        if not args.quiet:
            print(f"==> TSV padding mode: loading {args.tsv}")

        # Initialize RNG for padding (separate from inference RNG for reproducibility)
        pad_rng = np.random.RandomState(args.seed)

        adata = pad_adata_with_tsv(
            adata=adata,
            tsv_path=args.tsv,
            pert_col=args.pert_col,
            control_pert=control_pert,
            rng=pad_rng,
            quiet=args.quiet,
        )

    # optional filter by cell types
    if args.celltype_col and args.celltypes:
        keep_cts = [ct.strip() for ct in args.celltypes.split(",")]
        if cell_type_onehot_map is not None:
            available_cell_types = {str(k) for k in cell_type_onehot_map.keys()}
            missing_in_map = [ct for ct in keep_cts if ct not in available_cell_types]
            if missing_in_map and not args.quiet:
                preview = ", ".join(missing_in_map[:5])
                if len(missing_in_map) > 5:
                    preview += ", ..."
                print(
                    f"Warning: {len(missing_in_map)} requested cell types "
                    "not found in saved mapping "
                    f"(examples: {preview})."
                )
        if args.celltype_col not in adata.obs:
            raise ValueError(f"Column '{args.celltype_col}' not in adata.obs")
        n0 = adata.n_obs
        adata = adata[adata.obs[args.celltype_col].isin(keep_cts)].copy()
        if not args.quiet:
            print(f"Filtered to {adata.n_obs} cells (from {n0}) for cell types: {keep_cts}")

    needs_virtual_padding = (
        args.all_perts or (args.min_cells is not None) or (args.max_cells is not None)
    )
    if needs_virtual_padding:
        if args.pert_col not in adata.obs:
            raise KeyError(f"Perturbation column '{args.pert_col}' not found in adata.obs")

        adata.obs = adata.obs.copy()
        adata.obs[args.pert_col] = adata.obs[args.pert_col].astype(str)

    # optionally expand controls to cover every perturbation in the map
    if args.all_perts:
        observed_perts = set(adata.obs[args.pert_col].values)
        missing_perts = [p for p in pert_names_in_map if p not in observed_perts]

        if missing_perts:
            ctrl_mask_all_perts = adata.obs[args.pert_col] == control_pert_str
            if not bool(np.any(ctrl_mask_all_perts)):
                raise ValueError(
                    "--all-perts requested, but no control cells are available "
                    "to template new perturbations."
                )

            ctrl_template = adata[ctrl_mask_all_perts].copy()
            ctrl_template.obs = ctrl_template.obs.copy()
            ctrl_template.obs[args.pert_col] = ctrl_template.obs[args.pert_col].astype(str)

            if args.virtual_cells_per_pert is not None:
                if args.virtual_cells_per_pert <= 0:
                    raise ValueError(
                        "--virtual-cells-per-pert must be a positive integer if provided."
                    )
                if ctrl_template.n_obs > args.virtual_cells_per_pert:
                    virtual_rng = np.random.RandomState(args.seed)
                    sampled_idx = virtual_rng.choice(
                        ctrl_template.n_obs, size=args.virtual_cells_per_pert, replace=False
                    )
                    ctrl_template = ctrl_template[sampled_idx].copy()
                    ctrl_template.obs = ctrl_template.obs.copy()
                    ctrl_template.obs[args.pert_col] = ctrl_template.obs[args.pert_col].astype(str)
                    if not args.quiet:
                        print(
                            "--all-perts: limiting virtual control template to "
                            f"{ctrl_template.n_obs} cells per perturbation "
                            f"(requested {args.virtual_cells_per_pert})."
                        )

            virtual_blocks: list[sc.AnnData] = []
            for pert_name in missing_perts:
                clone = ctrl_template.copy()
                clone.obs = clone.obs.copy()
                clone.obs[args.pert_col] = pert_name
                clone.obs_names = [f"{obs_name}__virt_{pert_name}" for obs_name in clone.obs_names]
                virtual_blocks.append(clone)

            adata = sc.concat([adata, *virtual_blocks], axis=0, join="inner")

            if not args.quiet:
                preview = ", ".join(missing_perts[:5])
                if len(missing_perts) > 5:
                    preview += ", ..."
                print(
                    f"Added virtual control copies for {len(missing_perts)} perturbations"
                    f" ({preview if preview else 'n/a'}). Total cells: {adata.n_obs}."
                )
        elif not args.quiet:
            print("--all-perts requested, but all perturbations already present in AnnData.")

    # ensure each perturbation meets the minimum count by cloning controls
    if args.min_cells is not None:
        if args.min_cells <= 0:
            raise ValueError("--min-cells must be a positive integer if provided.")

        ctrl_mask_min_cells = adata.obs[args.pert_col] == control_pert_str
        if not bool(np.any(ctrl_mask_min_cells)):
            raise ValueError(
                "--min-cells requested, but no control cells are available for cloning."
            )

        pad_rng = np.random.RandomState(args.seed)
        ctrl_pool = adata[ctrl_mask_min_cells].copy()
        ctrl_pool.obs = ctrl_pool.obs.copy()
        virtual_blocks: list[sc.AnnData] = []

        pert_counts = adata.obs[args.pert_col].value_counts()
        for pert_name, count in pert_counts.items():
            deficit = int(args.min_cells) - int(count)
            if deficit <= 0:
                continue

            sampled_idx = pad_rng.choice(ctrl_pool.n_obs, size=deficit, replace=True)
            clone = ctrl_pool[sampled_idx].copy()
            clone.obs = clone.obs.copy()
            clone.obs[args.pert_col] = pert_name
            base_names = list(clone.obs_names)
            clone.obs_names = [
                f"{obs_name}__virt_{pert_name}__pad{idx + 1}"
                for idx, obs_name in enumerate(base_names)
            ]
            virtual_blocks.append(clone)

        if virtual_blocks:
            adata = sc.concat([adata, *virtual_blocks], axis=0, join="inner")
            if not args.quiet:
                preview = ", ".join(
                    [
                        f"{pert}:{args.min_cells}"
                        for pert, cnt in pert_counts.items()
                        if int(cnt) < int(args.min_cells)
                    ][:5]
                )
                if len(virtual_blocks) > 5:
                    preview += ", ..."
                total_added = sum(vb.n_obs for vb in virtual_blocks)
                print(
                    f"Added {total_added} padding cells to meet --min-cells "
                    f"(examples: {preview if preview else 'n/a'}). Total cells: {adata.n_obs}."
                )
        elif not args.quiet:
            print("--min-cells set, but all perturbations already meet the threshold.")

    # cap the number of cells per perturbation by subsampling
    if args.max_cells is not None:
        if args.max_cells <= 0:
            raise ValueError("--max-cells must be a positive integer if provided.")
        if args.min_cells is not None and args.max_cells < args.min_cells:
            raise ValueError("--max-cells cannot be smaller than --min-cells.")

        trim_rng = np.random.RandomState(args.seed + 1)
        keep_mask = np.ones(adata.n_obs, dtype=bool)
        pert_labels = adata.obs[args.pert_col].values

        unique_perts = np.unique(pert_labels)
        for pert_name in unique_perts:
            idxs = np.where(pert_labels == pert_name)[0]
            if len(idxs) <= args.max_cells:
                continue

            chosen = trim_rng.choice(idxs, size=args.max_cells, replace=False)
            chosen = np.sort(chosen)
            drop = np.setdiff1d(idxs, chosen, assume_unique=True)
            keep_mask[drop] = False

        if not np.all(keep_mask):
            original_n = adata.n_obs
            adata = adata[keep_mask].copy()
            if not args.quiet:
                total_dropped = original_n - adata.n_obs
                print(
                    "Subsampled perturbations exceeding --max-cells; "
                    f"dropped {total_dropped} cells. Total cells: {adata.n_obs}."
                )

    # select features: embeddings or genes
    if args.embed_key is None:
        X_in = to_dense(adata.X)  # [N, E_in]
        writes_to = (".X", None)  # write predictions to .X
    else:
        if args.embed_key not in adata.obsm:
            raise KeyError(f"Embedding key '{args.embed_key}' not found in adata.obsm")
        X_in = np.asarray(adata.obsm[args.embed_key])  # [N, E_in]
        writes_to = (".obsm", args.embed_key)  # write predictions to obsm[embed_key]

    if not args.quiet:
        print(
            f"Using {'adata.X' if args.embed_key is None else f'adata.obsm[{args.embed_key!r}]'} "
            f"as input features: shape {X_in.shape}"
        )

    # pick pert names; ensure they are strings
    if args.pert_col not in adata.obs:
        raise KeyError(f"Perturbation column '{args.pert_col}' not found in adata.obs")
    pert_names_all = adata.obs[args.pert_col].astype(str).values

    # derive batch indices (per-token integers) if needed
    batch_indices_all: np.ndarray | None = None
    if uses_batch_encoder:
        # locate batch column
        batch_col = args.batch_col
        if batch_col is None:
            candidates = [
                "gem_group",
                "gemgroup",
                "batch",
                "donor",
                "plate",
                "experiment",
                "lane",
                "batch_id",
            ]
            batch_col = next((c for c in candidates if c in adata.obs), None)
        if batch_col is not None and batch_col in adata.obs:
            raw_labels = adata.obs[batch_col].astype(str).values
            if batch_onehot_map is None:
                warnings.warn(
                    "Model has a batch encoder, but no batch one-hot map was found at any of: "
                    + ", ".join(batch_onehot_map_candidates)
                    + ". "
                    "Batch info will be ignored; predictions may degrade.",
                    stacklevel=1,
                )
                uses_batch_encoder = False
            else:
                # Convert labels to indices using saved map
                label_to_idx: dict[str, int] = {}
                for k, v in batch_onehot_map.items():
                    key = str(k)
                    idx = argmax_index_from_any(v, expected_dim=batch_dim)
                    if idx is not None:
                        label_to_idx[key] = idx
                idxs = np.zeros(len(raw_labels), dtype=np.int64)
                misses = 0
                for i, lab in enumerate(raw_labels):
                    if lab in label_to_idx:
                        idxs[i] = label_to_idx[lab]
                    else:
                        misses += 1
                        idxs[i] = 0  # fallback to zero
                if misses and not args.quiet:
                    print(
                        f"Warning: {misses} / {len(raw_labels)} batch labels "
                        "not found in saved mapping; using index 0 as fallback."
                    )
                batch_indices_all = idxs
        else:
            if not args.quiet:
                print(
                    "Batch encoder present, but no batch column found; "
                    "proceeding without batch indices."
                )
            uses_batch_encoder = False

    # -----------------------
    # 4) Build control template on the fly & simulate ALL cells (controls included)
    # -----------------------
    rng = np.random.RandomState(args.seed)

    # Identify control vs non-control
    ctl_mask = pert_names_all == control_pert_str
    n_controls = int(ctl_mask.sum())
    n_total = adata.n_obs
    n_nonctl = n_total - n_controls
    if not args.quiet:
        print(f"Cells: total={n_total}, control={n_controls}, non-control={n_nonctl}")

    # Initialize prediction storage with originals; overwrite all rows, including controls.
    if writes_to[0] == ".X":
        sim_X = X_in.astype(np.float32, copy=True)
        out_target = "X"
    else:
        sim_obsm = X_in.astype(np.float32, copy=True)
        out_target = f"obsm['{writes_to[1]}']"

    store_raw_expression = (
        args.embed_key is not None and args.embed_key != "X_hvg" and output_space == "gene"
    ) or (args.embed_key is not None and output_space == "all")
    counts_expected = store_raw_expression
    counts_out_target: str | None = None
    counts_obsm_key: str | None = None
    sim_counts: np.ndarray | None = None
    counts_written = False

    if counts_expected:
        if output_space == "gene":
            counts_out_target = "obsm['X_hvg']"
            counts_obsm_key = "X_hvg"
        elif output_space == "all":
            counts_out_target = "X"
            if writes_to[0] == ".X":
                sim_counts = sim_X

    # Group labels for set-to-set behavior
    if args.celltype_col and args.celltype_col in adata.obs:
        group_labels = adata.obs[args.celltype_col].astype(str).values
        unique_groups = np.unique(group_labels)
    else:
        group_labels = np.array(["__ALL__"] * n_total)
        unique_groups = np.array(["__ALL__"])

    # Control pools (group-specific with fallback to global)
    all_control_indices = np.where(ctl_mask)[0]

    def group_control_indices(group_name: str) -> np.ndarray:
        if group_name == "__ALL__":
            return all_control_indices
        grp_mask = group_labels == group_name
        grp_ctl = np.where(grp_mask & ctl_mask)[0]
        return grp_ctl if len(grp_ctl) > 0 else all_control_indices

    # default pert vector when unmapped label shows up
    control_map_key = pert_name_lookup.get(control_pert_str, control_pert)
    if control_map_key in pert_onehot_map:
        default_pert_vec = pert_onehot_map[control_map_key].float().clone()
    else:
        default_pert_vec = torch.zeros(pert_dim, dtype=torch.float32)
        if pert_dim and pert_dim > 0:
            default_pert_vec[0] = 1.0

    if not args.quiet:
        print(
            "Running virtual experiment "
            "(homogeneous per-perturbation forward passes; controls included)..."
        )

    model_device = next(model.parameters()).device
    with torch.no_grad():
        if use_manifest:
            for batch_meta in manifest_batches:
                if batch_meta["cell_set_len"] != cell_set_len:
                    raise ValueError("batch manifest cell_set_len does not match the loaded model")
                pert = str(batch_meta["perturbation"])
                target_rows = np.asarray(
                    [obs_name_to_row[n] for n in batch_meta["target_obs_names"]],
                    dtype=np.int64,
                )
                control_rows = np.asarray(
                    [obs_name_to_row[n] for n in batch_meta["control_obs_names"]],
                    dtype=np.int64,
                )
                map_key = pert_name_lookup.get(pert, pert)
                vec = pert_onehot_map.get(map_key, None)
                if vec is None:
                    vec = default_pert_vec
                idx_window = target_rows
                ctrl_window = control_rows
                win_size = len(idx_window)
                ctrl_basal = X_in[ctrl_window, :]
                pert_oh = vec.float().unsqueeze(0).repeat(win_size, 1)
                if uses_batch_encoder:
                    bi = torch.tensor(batch_meta["batch_indices"], dtype=torch.long)
                else:
                    bi = None
                batch = prepare_batch(
                    ctrl_basal,
                    pert_oh,
                    bi,
                    [pert] * win_size,
                    model_device,
                )
                batch_out = model.predict_step(batch, batch_idx=0, padded=False)
                if (
                    counts_expected
                    and writes_to[0] == ".X"
                    and ("pert_cell_counts_preds" in batch_out)
                    and (batch_out["pert_cell_counts_preds"] is not None)
                ):
                    preds = (
                        batch_out["pert_cell_counts_preds"]
                        .detach()
                        .cpu()
                        .numpy()
                        .astype(np.float32)
                    )
                else:
                    preds = batch_out["preds"].detach().cpu().numpy().astype(np.float32)
                counts_preds = None
                if counts_expected and ("pert_cell_counts_preds" in batch_out):
                    counts_tensor = batch_out.get("pert_cell_counts_preds")
                    if counts_tensor is not None:
                        counts_preds = counts_tensor.detach().cpu().numpy().astype(np.float32)
                if counts_preds is not None:
                    if sim_counts is None:
                        target_dim = counts_preds.shape[1]
                        if output_space == "gene":
                            if counts_obsm_key and counts_obsm_key in adata.obsm:
                                existing = np.asarray(adata.obsm[counts_obsm_key])
                                if existing.shape[1] == target_dim:
                                    sim_counts = existing.astype(np.float32, copy=True)
                                else:
                                    sim_counts = np.zeros((n_total, target_dim), dtype=np.float32)
                            else:
                                sim_counts = np.zeros((n_total, target_dim), dtype=np.float32)
                        elif writes_to[0] == ".X":
                            sim_counts = sim_X
                        else:
                            sim_counts = np.zeros((n_total, target_dim), dtype=np.float32)
                    if sim_counts.shape[1] != counts_preds.shape[1]:
                        raise ValueError(
                            "Predicted counts dimension mismatch: "
                            f"expected {sim_counts.shape[1]} but got {counts_preds.shape[1]}"
                        )
                    sim_counts[idx_window, :] = counts_preds
                    counts_written = True
                if writes_to[0] == ".X":
                    if preds.shape[1] == sim_X.shape[1]:
                        sim_X[idx_window, :] = preds
                    else:
                        if "X_state_pred" not in adata.obsm:
                            adata.obsm["X_state_pred"] = np.zeros(
                                (n_total, preds.shape[1]), dtype=np.float32
                            )
                        adata.obsm["X_state_pred"][idx_window, :] = preds
                        out_target = "obsm['X_state_pred']"
                elif preds.shape[1] == sim_obsm.shape[1]:
                    sim_obsm[idx_window, :] = preds
                else:
                    side_key = f"{writes_to[1]}_pred"
                    if side_key not in adata.obsm:
                        adata.obsm[side_key] = np.zeros((n_total, preds.shape[1]), dtype=np.float32)
                    adata.obsm[side_key][idx_window, :] = preds
                    out_target = f"obsm['{side_key}']"
        else:
            for g in unique_groups:
                grp_idx = np.where(group_labels == g)[0]
                if len(grp_idx) == 0:
                    continue

                # control pool for this group (fallback to global if empty)
                grp_ctrl_pool = group_control_indices(g)
                if len(grp_ctrl_pool) == 0:
                    if not args.quiet:
                        print(
                            f"Group '{g}': no control cells available anywhere; "
                            "leaving rows unchanged."
                        )
                    continue

                # --- iterate by perturbation so each forward pass is homogeneous ---
                grp_perts = np.unique(pert_names_all[grp_idx])
                POSTFIX_WIDTH = 30
                pbar = tqdm(
                    grp_perts,
                    desc=f"Group {g}",
                    # r_bar already has n/total, time, rate, and postfix.
                    bar_format="{l_bar}{bar}{r_bar}",
                    dynamic_ncols=True,
                    disable=args.quiet,
                )
                for p in pbar:
                    current_postfix = f"Pert: {p}"
                    pbar.set_postfix_str(f"{current_postfix:<{POSTFIX_WIDTH}.{POSTFIX_WIDTH}}")

                    idxs = grp_idx[pert_names_all[grp_idx] == p]
                    if len(idxs) == 0:
                        continue

                    # one-hot vector for this perturbation (repeat across window)
                    map_key = pert_name_lookup.get(p, p)
                    vec = pert_onehot_map.get(map_key, None)
                    if vec is None:
                        vec = default_pert_vec
                        if not args.quiet:
                            print(
                                f"  (group {g}) pert '{p}' not in mapping; "
                                "using control fallback one-hot."
                            )

                    start = 0
                    while start < len(idxs):
                        end = min(start + cell_set_len, len(idxs))
                        idx_window = idxs[start:end]
                        win_size = len(idx_window)

                        # 1) Sample matched control basals (with replacement)
                        sampled_ctrl_idx = rng.choice(grp_ctrl_pool, size=win_size, replace=True)
                        ctrl_basal = X_in[sampled_ctrl_idx, :]  # [win, E_in]

                        # 2) Build homogeneous pert one-hots
                        pert_oh = vec.float().unsqueeze(0).repeat(win_size, 1)  # [win, pert_dim]

                        # 3) Batch indices (optional)
                        if uses_batch_encoder and batch_indices_all is not None:
                            bi = torch.tensor(
                                batch_indices_all[idx_window], dtype=torch.long
                            )  # [win]
                        else:
                            bi = None

                        # 4) Forward pass (homogeneous pert in this window)
                        batch = prepare_batch(
                            ctrl_basal_np=ctrl_basal,
                            pert_onehots=pert_oh,
                            batch_indices=bi,
                            pert_names=[p] * win_size,
                            device=model_device,
                        )
                        batch_out = model.predict_step(batch, batch_idx=0, padded=False)

                        # 5) Choose output to write
                        if (
                            counts_expected
                            and writes_to[0] == ".X"
                            and ("pert_cell_counts_preds" in batch_out)
                            and (batch_out["pert_cell_counts_preds"] is not None)
                        ):
                            preds = (
                                batch_out["pert_cell_counts_preds"]
                                .detach()
                                .cpu()
                                .numpy()
                                .astype(np.float32)
                            )  # [win, G]
                        else:
                            preds = (
                                batch_out["preds"].detach().cpu().numpy().astype(np.float32)
                            )  # [win, D]

                        counts_preds = None
                        if counts_expected and ("pert_cell_counts_preds" in batch_out):
                            counts_tensor = batch_out.get("pert_cell_counts_preds")
                            if counts_tensor is not None:
                                counts_preds = (
                                    counts_tensor.detach().cpu().numpy().astype(np.float32)
                                )

                        if counts_preds is not None:
                            if sim_counts is None:
                                target_dim = counts_preds.shape[1]
                                if output_space == "gene":
                                    if counts_obsm_key and counts_obsm_key in adata.obsm:
                                        existing = np.asarray(adata.obsm[counts_obsm_key])
                                        if existing.shape[1] == target_dim:
                                            sim_counts = existing.astype(np.float32, copy=True)
                                        else:
                                            if not args.quiet:
                                                print(
                                                    "Dimension mismatch for existing "
                                                    f"obsm['{counts_obsm_key}'] "
                                                    f"(got {existing.shape[1]} vs "
                                                    f"predictions {target_dim}). "
                                                    "Reinitializing storage with zeros."
                                                )
                                            sim_counts = np.zeros(
                                                (n_total, target_dim), dtype=np.float32
                                            )
                                    else:
                                        sim_counts = np.zeros(
                                            (n_total, target_dim), dtype=np.float32
                                        )
                                else:  # output_space == "all"
                                    if writes_to[0] == ".X":
                                        sim_counts = sim_X
                                    else:
                                        sim_counts = np.zeros(
                                            (n_total, target_dim), dtype=np.float32
                                        )
                            if sim_counts.shape[1] != counts_preds.shape[1]:
                                raise ValueError(
                                    "Predicted counts dimension mismatch: "
                                    f"expected {sim_counts.shape[1]} "
                                    f"but got {counts_preds.shape[1]}"
                                )
                            sim_counts[idx_window, :] = counts_preds
                            counts_written = True

                        # 6) Write predictions for these rows (controls included)
                        if writes_to[0] == ".X":
                            if preds.shape[1] == sim_X.shape[1]:
                                sim_X[idx_window, :] = preds
                            else:
                                if not args.quiet:
                                    print(
                                        f"Dimension mismatch for X "
                                        f"(got {preds.shape[1]} vs {sim_X.shape[1]}). "
                                        f"Falling back to adata.obsm['X_state_pred']."
                                    )
                                if "X_state_pred" not in adata.obsm:
                                    adata.obsm["X_state_pred"] = np.zeros(
                                        (n_total, preds.shape[1]), dtype=np.float32
                                    )
                                adata.obsm["X_state_pred"][idx_window, :] = preds
                                out_target = "obsm['X_state_pred']"
                        else:
                            if preds.shape[1] == sim_obsm.shape[1]:
                                sim_obsm[idx_window, :] = preds
                            else:
                                side_key = f"{writes_to[1]}_pred"
                                if not args.quiet:
                                    print(
                                        f"Dimension mismatch for obsm['{writes_to[1]}'] "
                                        f"(got {preds.shape[1]} vs {sim_obsm.shape[1]}). "
                                        f"Writing to adata.obsm['{side_key}'] instead."
                                    )
                                if side_key not in adata.obsm:
                                    adata.obsm[side_key] = np.zeros(
                                        (n_total, preds.shape[1]), dtype=np.float32
                                    )
                                adata.obsm[side_key][idx_window, :] = preds
                                out_target = f"obsm['{side_key}']"

                        start = end  # next window

    # Clip gene-space predictions to keep downstream eval consistent.
    if output_space in {"gene", "all"}:
        if out_target == "X":
            clip_array(sim_X)
        elif out_target.startswith("obsm['") and out_target.endswith("']"):
            pred_key = out_target[6:-2]
            if writes_to[0] == ".obsm" and pred_key == writes_to[1]:
                clip_array(sim_obsm)
            elif pred_key in adata.obsm:
                clip_array(adata.obsm[pred_key])
        else:
            if writes_to[0] == ".X":
                clip_array(sim_X)
            else:
                clip_array(sim_obsm)

        if counts_written and sim_counts is not None:
            clip_array(sim_counts)

    # -----------------------
    # 5) Persist the updated AnnData
    # -----------------------
    output_path = args.output or args.adata.replace(".h5ad", "_simulated.h5ad")
    output_is_npy = output_path.lower().endswith(".npy")

    if counts_expected and not counts_written and not args.quiet:
        print(
            "Warning: Model configured to produce gene counts, "
            "but no predicted counts were returned; "
            "counts will not be saved."
        )

    pred_matrix = None
    if writes_to[0] == ".X":
        if out_target == "X":
            adata.X = sim_X
            pred_matrix = sim_X
        elif out_target.startswith("obsm['") and out_target.endswith("']"):
            pred_key = out_target[6:-2]
            pred_matrix = adata.obsm.get(pred_key)
        else:
            pred_matrix = sim_X
    else:
        if use_manifest:
            if sim_obsm.shape[1] != adata.n_vars:
                raise ValueError(
                    "manifest replay prediction width does not match ordered var_names"
                )
            adata.X = sim_obsm
            pred_matrix = sim_obsm
            out_target = "X"
        elif out_target == f"obsm['{writes_to[1]}']":
            adata.obsm[writes_to[1]] = sim_obsm
            pred_matrix = sim_obsm
        elif out_target.startswith("obsm['") and out_target.endswith("']"):
            pred_key = out_target[6:-2]
            pred_matrix = adata.obsm.get(pred_key)
        else:
            pred_matrix = sim_obsm

    if counts_written and sim_counts is not None:
        if output_space == "gene":
            key = counts_obsm_key or "X_hvg"
            adata.obsm[key] = sim_counts
        elif output_space == "all":
            adata.X = sim_counts

    if output_is_npy:
        if pred_matrix is None:
            raise ValueError("Predictions matrix is unavailable; cannot write .npy output")
        np.save(output_path, np.asarray(pred_matrix))
    else:
        adata.write_h5ad(output_path)

    # -----------------------
    # 6) Summary
    # -----------------------
    print("\n=== Inference complete ===")
    print(f"Input cells:         {n_total}")
    print(f"Controls simulated:  {n_controls}")
    print(f"Treated simulated:   {n_nonctl}")
    if output_is_npy:
        shape_str = (
            " x ".join(str(dim) for dim in pred_matrix.shape)
            if pred_matrix is not None
            else "unknown"
        )
        print(f"Wrote predictions array (shape: {shape_str})")
        print(f"Saved NumPy file:    {output_path}")
    else:
        print(f"Wrote predictions to adata.{out_target}")
        print(f"Saved:               {output_path}")
    if counts_written and counts_out_target:
        print(f"Saved count predictions to adata.{counts_out_target}")
