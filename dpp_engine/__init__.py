"""DPP Structure Engine.

A structure-recognition, decomposition, similarity-search and
structure--property engine for diketopyrrolopyrrole (DPP) based conjugated
polymers.

The package is organised into:

* ``dpp_engine.chem``  -- molecular-graph representations, DPP decomposition,
  side-chain descriptors, identity rules and similarity measures.
* ``dpp_engine.data``  -- read-only ingestion of the DPP Atlas, snapshotting
  with checksum manifests, and the engine's own portable SQLite store.
* ``dpp_engine.cli``   -- command-line interface.
"""

__version__ = "0.1.0"

# Absolute path to the repository root (used to locate the read-only atlas and
# the output directory without hard-coding personal paths).
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BOHRIUM_DIR = PROJECT_ROOT / "bohrium"
INPUT_SNAPSHOT_DIR = BOHRIUM_DIR / "inputs"
OUTPUT_DIR = BOHRIUM_DIR

# Default location of the source DPP Atlas.  Resolved at import time from the
# ``DPP_ATLAS_DIR`` environment variable when set, otherwise from the project
# location (a sibling directory of the project root).  No personal path is
# hard-coded into distributable code.
import os as _os

def _default_atlas_dir() -> Path:
    env = _os.environ.get("DPP_ATLAS_DIR")
    if env:
        return Path(env)
    return PROJECT_ROOT.parent / "Organic thermoelectrics" / "bohrium" / "dpp-atlas"

DEFAULT_ATLAS_DIR = _default_atlas_dir()

__all__ = [
    "__version__",
    "PROJECT_ROOT",
    "BOHRIUM_DIR",
    "INPUT_SNAPSHOT_DIR",
    "OUTPUT_DIR",
    "DEFAULT_ATLAS_DIR",
]
