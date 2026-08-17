"""Download and prepare the Search-R1 E5 index and Wikipedia corpus."""

from __future__ import annotations

import argparse
import gzip
import os
import shutil
import tarfile
from pathlib import Path

from huggingface_hub import hf_hub_download

INDEX_REPO = "PeterJinGo/wiki-18-e5-index"
CORPUS_REPO = "PeterJinGo/wiki-18-corpus"
CORPUS_MEMBER = "data00/jiajie_jin/flashrag_indexes/wiki_dpr_100w/wiki_dump.jsonl"


def _copy_streams(sources: list[Path], destination: Path) -> None:
    temporary = destination.with_suffix(destination.suffix + ".partial")
    with temporary.open("wb") as output:
        for source in sources:
            with source.open("rb") as input_file:
                shutil.copyfileobj(input_file, output, length=16 * 1024 * 1024)
    os.replace(temporary, destination)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-dir", required=True)
    args = parser.parse_args()

    data_dir = Path(args.local_dir).expanduser().resolve()
    data_dir.mkdir(parents=True, exist_ok=True)
    parts = [
        Path(
            hf_hub_download(
                repo_id=INDEX_REPO,
                filename=name,
                repo_type="dataset",
                local_dir=data_dir,
            )
        )
        for name in ("part_aa", "part_ab")
    ]
    index_path = data_dir / "e5_Flat.index"
    if not index_path.exists():
        _copy_streams(parts, index_path)

    compressed_path = Path(
        hf_hub_download(
            repo_id=CORPUS_REPO,
            filename="wiki-18.jsonl.gz",
            repo_type="dataset",
            local_dir=data_dir,
        )
    )
    archive_path = data_dir / "wiki-18.jsonl.tar"
    if not archive_path.exists():
        temporary = archive_path.with_suffix(".tar.partial")
        with (
            gzip.open(compressed_path, "rb") as input_file,
            temporary.open("wb") as output,
        ):
            shutil.copyfileobj(input_file, output, length=16 * 1024 * 1024)
        os.replace(temporary, archive_path)

    corpus_path = data_dir / "corpus" / "wiki_dump.jsonl"
    if not corpus_path.exists():
        corpus_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = corpus_path.with_suffix(".jsonl.partial")
        with tarfile.open(archive_path) as archive:
            member = archive.getmember(CORPUS_MEMBER)
            source = archive.extractfile(member)
            if source is None:
                raise RuntimeError(
                    f"Could not read {CORPUS_MEMBER} from {archive_path}"
                )
            with source, temporary.open("wb") as output:
                shutil.copyfileobj(source, output, length=16 * 1024 * 1024)
        os.replace(temporary, corpus_path)

    print(f"FAISS index: {index_path}")
    print(f"JSONL corpus: {corpus_path}")


if __name__ == "__main__":
    main()
