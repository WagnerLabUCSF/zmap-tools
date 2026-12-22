"""Default paths. Importing this module creates no directories."""

import os
from pathlib import Path

RESULTS_DIR = "zmap_results"
_DRIVE = Path("/content/drive/MyDrive")


def cache_root() -> Path:
    home = os.environ.get("ZMAP_HOME", "").strip()
    return Path(home).expanduser() if home else Path.home() / ".zmap_cache"


def reference_dir() -> Path:
    if (_DRIVE / "zmap").exists():
        return _DRIVE / "zmap" / "h5ad"
    return cache_root() / "reference_h5ads"


def marker_dir() -> Path:
    if _DRIVE.exists():
        return _DRIVE / "zmap" / "markers"
    return cache_root() / "consensus_markers"


def encoder_dir() -> Path:
    return cache_root() / "encoder_models"


def index_dir() -> Path:
    return cache_root() / "search_indices"
