"""Load config.yaml and turn every path into a full path."""
from pathlib import Path

import yaml

# Shutter_Sense/ folder (one level above this file)
PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_config(path=None):
    """Read config.yaml. Relative paths are taken from the Shutter_Sense folder; ~ means home."""
    path = Path(path) if path else PROJECT_ROOT / "config.yaml"
    with open(path) as f:
        cfg = yaml.safe_load(f)

    for key, value in cfg["paths"].items():
        p = Path(value).expanduser()
        cfg["paths"][key] = p if p.is_absolute() else PROJECT_ROOT / p

    cfg["paths"]["results_dir"].mkdir(parents=True, exist_ok=True)
    cfg["paths"]["data_dir"].mkdir(parents=True, exist_ok=True)
    return cfg
