"""Optional prepared dataset access; ordinary explicit-input runs do not load it."""

from alphadiana.data_preprocess import open_dataset, read_manifest

__all__ = ["open_dataset", "read_manifest"]
