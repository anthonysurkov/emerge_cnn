"""Performance benchmarks for the EMERGe CNN training pipeline."""

import argparse
from pathlib import Path
from time import perf_counter
from statistics import median
from tempfile import TemporaryDirectory

import pandas as pd
import numpy as np
from sklearn.model_selection import KFold, train_test_split

from . import train as training, cache
from .truth import EMERGeDataset, Split
from .config import EMERGeModelHyperparams
from .model import configure_model
from .utils import get_device


def parallelization_time_benchmark(csv: Path) -> None:
    """
    Benchmarks end-to-end fold training time using one, two, and four
    concurrent workers on a fixed subsample of 200,000 guides.
    Trains four identical fold partitions for ten epochs, repeating
    each worker configuration twice. Reports median wall-clock time
    and speedup relative to serial training.
    """
    df = pd.read_csv(csv).sample(n=200000, random_state=42)
    data = EMERGeDataset(df)

    splits = []
    for remain, test in KFold(
        n_splits=4, shuffle=True, random_state=42
    ).split(np.arange(len(data))):
        train_idx, val_idx = train_test_split(
            remain, test_size=0.10, random_state=42
        )
        splits.append(Split(train_idx, val_idx, test))

    parameters = EMERGeModelHyperparams(
        seed=42,
        alpha=0.25,
        model_spec=configure_model(),
        max_epochs=10,
        patience=10
    )

    timings = {}

    with TemporaryDirectory() as tmp:
        training.CKPT_DIR = Path(tmp) / "ckpts"
        cache.CACHE_DIR = Path(tmp) / "cache"

        for workers in (1, 2, 4):
            elapsed = []

            for _ in range(2):
                start = perf_counter()

                training.train(
                    data, splits, parameters,
                    max_workers=workers,
                    verbose=False
                )

                elapsed.append(perf_counter() - start)

            timings[workers] = median(elapsed)

    print(f"\nDevice: {get_device()}")
    for workers, seconds in timings.items():
        speedup = timings[1] / seconds
        print(f"{workers} workers: {seconds:.2f}s ({speedup:.2f}x)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("csv", type=Path)
    args = parser.parse_args()
    parallelization_time_benchmark(args.csv)
