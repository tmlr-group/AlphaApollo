"""Audit the retained independent STATE blocks; expose only purchased evidence."""

from pathlib import Path

import numpy as np

from examples.bio.minicell.assets import frozen, require, sha
from examples.bio.minicell.bank import load_head

from .config import digest, read, save


def contained(root, relative):
    path = (root / relative).resolve()
    require(path.is_relative_to(root.resolve()), "artifact escapes its source root")
    return path


def load_cells(path, candidate, genes, cell_context="k562"):
    import anndata as ad

    matrix = ad.read_h5ad(path)
    require(matrix.shape == (72, 2000), "STATE block must contain 8 targets and 64 controls")
    require(matrix.var_names.tolist() == genes, "STATE gene axis differs")
    require(
        matrix.obs_names.is_unique and set(matrix.obs.cell_line) == {cell_context},
        "STATE cell axis differs",
    )
    targets = np.asarray(matrix.obs.gene == candidate)
    controls = np.asarray(matrix.obs.gene == "non-targeting")
    require(targets.sum() == 8 and controls.sum() == 64, "invalid block labels")
    values = np.asarray(matrix.X)
    require(
        np.issubdtype(values.dtype, np.floating) and np.isfinite(values).all(),
        "nonfinite STATE cells",
    )
    # Preserve the original dtype and paired-control mean subtraction.
    delta = values[targets].mean(axis=0) - values[controls].mean(axis=0)
    return matrix, delta


def export_bank(source, assets, output):
    source, assets, output = map(Path, (source, assets, output))
    require(not output.exists(), "export destination already exists")
    from .audit import canonical_assets

    canonical_assets(assets)
    manifest = read(source / "manifest.json")
    require(
        sha(source / "manifest.json")
        == "e0ae01aab101b2acebf6a0ef747d2abd14eca59d850b74dac9fd893075433fd2",
        "source manifest changed",
    )
    axes = read(assets / "axes.json")
    require(
        axes["test_ids"] == manifest["candidate_ids"] == frozen()["candidate_ids"],
        "candidate axis changed",
    )
    require(
        axes["phenotype_ids"] == manifest["phenotype_ids"] == frozen()["phenotype_ids"],
        "phenotype axis changed",
    )
    require(
        sha(assets / "head.npz")
        == "7adb8677c746d176ba02f230995cb4a8b1025a57aefdb183aec02961f9ba742c",
        "native head changed",
    )
    projection = [manifest["gene_ids"].index(g) for g in axes["gene_ids"]]
    require(
        len(set(projection)) == 1694 and len(set(axes["train_ids"])) == 60, "mapper axes changed"
    )
    bank = np.empty((3, 100, 11, 1694), dtype=np.float64)
    entries = []
    for group in range(3):
        seen = set()
        for path in sorted(
            (source / f"repetition-{group}/paired-state/blocks").glob("*/prediction.json")
        ):
            record = read(path)
            key = record["key"]
            binding = key["binding"]
            candidate, ordinal = key["candidate"], key["block_index"]
            require(digest(key) == path.parent.name, "block key hash changed")
            require(
                binding["candidates"] == axes["test_ids"]
                and binding["gene_ids"] == manifest["gene_ids"],
                "block axes changed",
            )
            require(
                binding["repetition"] == manifest["repetitions"][group]
                and binding["cells_per_block"] == 8,
                "block repetition changed",
            )
            require(binding["basal_sha256"] == manifest["basal_sha256"], "block basal changed")
            for field in ("checkpoint_sha256", "model_spec_digest"):
                require(binding[field] == manifest["identity"][field], "STATE identity changed")
            require(
                candidate in axes["test_ids"] and type(ordinal) is int and 0 <= ordinal <= 10,
                "invalid block index",
            )
            require((candidate, ordinal) not in seen, "duplicate block")
            seen.add((candidate, ordinal))
            reservation = read(path.with_name("reservation.json"))
            seed_key = [
                binding["revision"],
                binding["context"],
                candidate,
                binding["repetition"],
                ordinal,
            ]
            seed = int.from_bytes(bytes.fromhex(digest(seed_key))[:4], "big")
            require(
                reservation["key"] == key and reservation["seed"] == seed,
                "candidate/ordinal seed pairing changed",
            )
            prediction = record["prediction"]
            require(
                prediction["sandbox_receipt"]["exit_code"] == 0
                and not prediction["sandbox_receipt"]["timed_out"],
                "failed STATE prediction",
            )
            ref = prediction["predicted_cells"]
            relative = f"repetition-{group}/artifacts/" + ref["location"]
            matrix_path = contained(source, relative)
            require(sha(matrix_path) == ref["hash"], "matrix hash changed")
            _, delta = load_cells(
                matrix_path, candidate, manifest["gene_ids"], manifest["cell_context"]
            )
            index = axes["test_ids"].index(candidate)
            bank[group, index, ordinal] = delta[projection]
            entries.append(
                {
                    "group": group,
                    "candidate": candidate,
                    "ordinal": ordinal,
                    "path": relative,
                    "sha256": ref["hash"],
                    "seed": seed,
                }
            )
        require(len(seen) == 1100, "incomplete RNG group")
    # The old exported group0 six-block tensor provides an independent retained check.
    old = assets.parent / "bank.npy"
    require(
        sha(old) == "b2727333891176a8cfbf7768d644f8ab8563e580707044827d101ef008cab921",
        "retained bank changed",
    )
    np.testing.assert_array_equal(bank[0, :, :6], np.load(old, allow_pickle=False))
    output.mkdir(parents=True)
    import shutil

    np.save(output / "blocks.npy", bank, allow_pickle=False)
    shutil.copyfile(assets / "head.npz", output / "head.npz")
    save(output / "axes.json", axes)
    save(output / "blocks.json", entries)
    prompts = {}
    for phenotype in axes["phenotype_ids"]:
        text = (assets / "prompts" / (phenotype + ".txt")).read_text(encoding="utf-8")
        # Retain the actual TRAIN context and remove the historical scoring instruction.
        require("Return ONLY a CSV" in text and "1353" in text, "unrecognized TRAIN prompt")
        prompts[phenotype] = text[: text.rindex("Return ONLY a CSV")].rstrip()
    save(output / "train-prompts.json", prompts)
    receipt = {
        "schema_version": 1,
        "kind": "independent_paired_blocks",
        "synthetic": False,
        "shape": list(bank.shape),
        "source_manifest_sha256": sha(source / "manifest.json"),
        "source_identity": manifest["identity"],
        "basal_sha256": manifest["basal_sha256"],
        "cell_context": manifest["cell_context"],
        "source_gene_ids": manifest["gene_ids"],
        "files": {
            name: sha(output / name)
            for name in ["blocks.npy", "head.npz", "axes.json", "blocks.json", "train-prompts.json"]
        },
        "blocks_verified": 3300,
        "group0_six_block_parity": "exact",
        "new_gpu_calls": 0,
        "test_labels_read": False,
    }
    save(output / "manifest.json", receipt)
    return receipt


class Bank:
    """Coordinator-only object. Neither this object nor its paths go to the Agent."""

    def __init__(self, root, expected_sha, source=None):
        self.root = Path(root)
        require(sha(self.root / "manifest.json") == expected_sha, "bank manifest changed")
        self.manifest = read(self.root / "manifest.json")
        require(
            self.manifest["kind"] == "independent_paired_blocks",
            "cumulative prefixes are not independent blocks",
        )
        for name in ["blocks.npy", "head.npz", "axes.json", "blocks.json", "train-prompts.json"]:
            require(
                sha(self.root / name) == self.manifest["files"][name], "bank input changed: " + name
            )
        if not self.manifest["synthetic"]:
            require(
                sha(self.root / "head.npz")
                == "7adb8677c746d176ba02f230995cb4a8b1025a57aefdb183aec02961f9ba742c",
                "native head changed",
            )
        self.axes = read(self.root / "axes.json")
        self.ids, self.phenotypes = self.axes["test_ids"], self.axes["phenotype_ids"]
        require(
            self.ids == frozen()["candidate_ids"] and self.phenotypes == frozen()["phenotype_ids"],
            "Mini_Cell axes changed",
        )
        require(
            len(set(self.axes["gene_ids"])) == 1694 and len(set(self.axes["train_ids"])) == 60,
            "mapper axes invalid",
        )
        require(not set(self.axes["train_ids"]) & set(self.ids), "TRAIN overlaps TEST")
        self.values = np.load(self.root / "blocks.npy", mmap_mode="r", allow_pickle=False)
        require(
            self.values.shape == (3, 100, 11, 1694) and np.isfinite(self.values).all(),
            "invalid bank tensor",
        )
        self.head = load_head(self.root / "head.npz")
        for key, shape in [
            ("x_mean", (1694,)),
            ("x_scale", (1694,)),
            ("coefficients", (50, 1694)),
            ("intercept", (50,)),
        ]:
            require(
                self.head[key].shape == shape and np.isfinite(self.head[key]).all(),
                "invalid head " + key,
            )
        require((self.head["x_scale"] > 0).all(), "invalid mapper scale")
        entries = read(self.root / "blocks.json")
        self.entries = {(e["group"], e["candidate"], e["ordinal"]): e for e in entries}
        require(len(entries) == len(self.entries) == 3300, "duplicate/missing block index")
        require(
            set(self.entries) == {(r, c, o) for r in range(3) for c in self.ids for o in range(11)},
            "block index differs",
        )
        self.source = Path(source) if source is not None else None
        self.prompts = read(self.root / "train-prompts.json")
        require(set(self.prompts) == set(self.phenotypes), "missing TRAIN context")

    def mapped(self, group, phenotype):
        pi = self.phenotypes.index(phenotype)
        return ((self.values[group] - self.head["x_mean"]) / self.head["x_scale"]) @ self.head[
            "coefficients"
        ][pi] + self.head["intercept"][pi]

    def matrix(self, group, purchases):
        """Only the coordinator supplies already reserved candidate/ordinal pairs."""
        import anndata as ad

        require(
            self.source is not None, "cell-level tools require the retained cell artifact store"
        )
        matrices = []
        for candidate, ordinal in purchases:
            entry = self.entries[group, candidate, ordinal]
            path = contained(self.source, entry["path"])
            require(sha(path) == entry["sha256"], "purchased cell matrix changed")
            matrix, _ = load_cells(
                path, candidate, self.manifest["source_gene_ids"], self.manifest["cell_context"]
            )
            matrix.obs_names = [f"{candidate}-{ordinal}-{i}" for i in range(72)]
            matrices.append(matrix)
        return ad.concat(matrices, join="inner", merge="same")
