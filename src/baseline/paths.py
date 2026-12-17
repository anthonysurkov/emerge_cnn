from pathlib import Path
import yaml


BASELINE_DIR = Path(__file__).resolve().parent
ROOT = BASELINE_DIR.parents[1]

with (ROOT / "config.yaml").open() as file:
    cfg = yaml.safe_load(file)

DATA_DIR = Path(cfg["paths"]["data_dir"])
if not DATA_DIR.is_absolute():
    DATA_DIR = ROOT / DATA_DIR

DATASET = cfg["baseline"]["dataset"]
RESULTS_DIR = BASELINE_DIR / "results"
DEFAULT_CSV = DATA_DIR / f"{DATASET}.csv"
DEFAULT_OUTDIR = RESULTS_DIR / DATASET
