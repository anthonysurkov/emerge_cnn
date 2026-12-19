"""Path manager for source code. Relies on config.yaml in project root."""

from pathlib import Path
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]

with open(PROJECT_ROOT / "config.yaml") as f:
    cfg = yaml.safe_load(f)

DATA_DIR = Path(cfg["paths"]["data_dir"])
CACHE_DIR = Path(cfg["paths"]["cache_dir"])
CKPT_DIR = Path(cfg["paths"]["ckpt_dir"])
