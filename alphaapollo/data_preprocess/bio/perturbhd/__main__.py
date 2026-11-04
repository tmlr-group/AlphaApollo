"""Compatibility entry for the canonical Diana __main__ provider."""

from alphadiana.data_preprocess.bio.perturbhd.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
