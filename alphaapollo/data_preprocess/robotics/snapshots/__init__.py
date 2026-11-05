"""Legacy resource package; catalogs are distributed only by Diana."""

import sys
from importlib import import_module

sys.modules[__name__] = import_module("alphadiana.data_preprocess.robotics.snapshots")
