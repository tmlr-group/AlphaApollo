"""Compatibility command for the Apollo replay example and installed Core UI."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from examples.basic.replay.serve import main  # noqa: E402

if __name__ == "__main__":
    main()
