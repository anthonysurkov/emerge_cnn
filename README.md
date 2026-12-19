# iEMERGe: Interpretable En Masse Evaluation of RNA Guides

This repository implements a convolutional neural network for modeling
sequence-dependent RNA editing efficiency from EMERGe assay data.
DeepLIFT attribution and orientation-preserving TF-MoDISco clustering are
used to identify sequence motifs associated with predicted editing efficiency.

**Associated publication:** [Pending submission]

## 1. Installation
Clone the repository:
```bash
git clone https://github.com/anthonysurkov/iEMERGe.git
cd emerge_cnn
```

### 1.1 Conda
```bash
conda create -n iemerge python=3.11
conda activate iemerge
pip install -r requirements.txt
```

### 1.2 Python .venv
```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 2. Entrypoints
Data, cache, and checkpoint directories are configured in `config.yaml`.

### 2.1 Input data
The software expects an EMERGe screen CSV containing the following
columns:

| Column | Description |
|---|---|
| `5to3` | Guide nucleotide sequence in the 5′-to-3′ orientation |
| `n` | Total read count |
| `k` | Edited read count |
| `mle` | Observed editing fraction (k/n) |

All sequences within a dataset must have equal length.

### 2.2 Command-line entrypoint
Run the analysis from the repository root:

```bash
python -m src.main path/to/screen.csv
```

By default, this trains and evaluates a model on a single stratified
80/10/10 training, validation, and test split.

#### Command-line arguments

| Argument | Default | Description |
|---|---|---|
| `csv` | Required | Path to the input EMERGe screen CSV |
| `--folds` | `1` | Number of outer cross-validation folds; 1 uses a single split |
| `--alpha` | `0.0` | Frequency-tempered loss weighting exponent |
| `--seed` | `42` | Random seed |
| `--max-workers` | `1` | Maximum number of parallel training processes |
| `--max-epochs` | `10000` | Maximum training epochs per fold, subject to early stopping |
| `--max-batches` | `None` | Optional limit on training batches per epoch for debugging |
| `--checkpoint-dir` | `None` | Existing checkpoint directory to use instead of training |
| `--through` | `eval` | Final analysis stage: `train`, `eval`, `attr`, or `clust` |
| `--reuse-attr` | `False` | Loads previously computed attributions instead of recomputing them |

### 2.3 Analysis stages

The `--through` argument specifies the final stage of the pipeline.
All preceding stages are executed unless existing checkpoints are
supplied.

| Stage | Description |
|---|---|
| `train` | Model fitting and checkpointing |
| `eval` | Held-out prediction and regression metrics |
| `attr` | DeepLIFT attribution and global attribution visualization |
| `clust` | Forward-only TF-MoDISco motif discovery |

### 2.4 Example usage

**Ten-fold cross-validation with parallel training:**
```bash
python -m src.main path/to/screen.csv \
    --folds 10 \
    --max-workers 4
```

**Frequency-tempered training and motif discovery:**
```bash
python -m src.main path/to/screen.csv \
    --folds 10 \
    --alpha 0.25 \
    --seed 42 \
    --max-workers 4 \
    --max-epochs 10000
```

**Analysis of previously trained models:**
```bash
python -m src.main path/to/screen.csv \
    --checkpoint-dir path/to/checkpoints \
    --through clust
```

**Motif discovery using cached attributions:**
```bash
python -m src.main path/to/screen.csv \
    --checkpoint-dir path/to/checkpoints \
    --through clust \
    --reuse-attr
```

### 2.5 Outputs

Each training run is assigned a deterministic identifier based on
its dataset, partition indices, and hyperparameters (run_uid).

Outputs are organized within the corresponding checkpoint directory:

```text
<run_uid>/
├── fold-0.pt
├── fold-1.pt
├── ...
└── results/
    ├── predictions.csv
    ├── metrics.json
    ├── attributions.npz
    ├── global_attr.png
    ├── modisco.h5
    └── modisco.rows.npz
```

### 2.6 Parallelization benchmark

The benchmark entry point measures training wall-clock time and
relative speedup as a function of parallel worker count.

```bash
python -m src.benchmark path/to/screen.csv
```

The optimal worker count depends on available computational resources
and dataset size.
