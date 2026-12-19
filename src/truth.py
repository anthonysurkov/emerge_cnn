"""
Truth.
Handles EMERGe dataset validation, tensor preparation, stratified
partitioning, and DataLoader construction.
Implements frequency-tempered loss weighting to account for imbalances in
observed editing fractions.
"""

from dataclasses import dataclass

import torch
import pandas as pd
import numpy as np
import numpy.typing as npt
from sklearn.model_selection import train_test_split, StratifiedKFold

from .config import nt_map
from .losses import log_choose


@dataclass
class Split:
    """Stores row indices for training, validation, and test partitions."""
    train_idx: npt.NDArray[np.int64]
    val_idx: npt.NDArray[np.int64]
    test_idx: npt.NDArray[np.int64]


class EMERGeDataset(torch.utils.data.Dataset):
    """
    Represents an EMERGe screen as a PyTorch-compatible dataset.
    Validates observations, integer-encodes nucleotide sequences, and
    precomputes tensors required for beta-binomial loss calculations.
    """
    def __init__(
        self,
        df: pd.DataFrame,
    ) -> None:
        self.validate_df(df)
        self.df = df.reset_index(drop=True)

        self.sequences = torch.tensor(
            [[nt_map[nt] for nt in seq] for seq in self.df["5to3"]],
            dtype=torch.long
        )
        self.n = torch.from_numpy(self.df["n"].to_numpy(dtype=np.float32))
        self.k = torch.from_numpy(self.df["k"].to_numpy(dtype=np.float32))
        self.mle = torch.from_numpy(self.df["mle"].to_numpy(dtype=np.float32))

        # precomputed for more efficient loss calculations
        self.log_binom = log_choose(self.n, self.k)

    def validate_df(self, df: pd.DataFrame) -> None:
        """
        Validates required columns, read counts, editing fractions, nucleotide
        identities, and sequence length consistency.
        """
        required = ["5to3", "n", "k", "mle"]
        missing = set(required) - set(df.columns)

        if missing:
            raise ValueError(f"Missing required columns: {sorted(missing)}")
        if df.empty:
            raise ValueError("Dataset cannot be empty")
        if df[required].isna().any().any():
            raise ValueError("Dataset contains missing values")
        for column in ("n", "k", "mle"):
            if not pd.api.types.is_numeric_dtype(df[column]):
                raise ValueError(f"{column} must be numeric")
            if not np.isfinite(df[column]).all():
                raise ValueError(f"{column} contains non-finite values")
        if (df["n"] <= 0).any():
            raise ValueError("n must be positive")
        if ((df["k"] < 0) | (df["k"] > df["n"])).any():
            raise ValueError("k must satisfy 0 <= k <= n")
        for column in ("n", "k"):
            if (df[column] % 1 != 0).any():
                raise ValueError(f"{column} must contain integer counts")
        if not df["mle"].between(0, 1).all():
            raise ValueError("mle must be between 0 and 1")
        valid_sequences = df["5to3"].map(
            lambda seq: isinstance(seq, str)
            and bool(seq)
            and set(seq).issubset(nt_map)
        )
        if not valid_sequences.all():
            raise ValueError("Dataset contains invalid sequences")
        if df["5to3"].str.len().nunique() != 1:
            raise ValueError("All sequences must have equal length")

    def __len__(self):
        """Return dataset length."""
        return len(self.df)

    def __getitem__(self, index):
        """Returns one torch item from the dataset, at the specified index."""
        return {
            "row_idx": torch.tensor(index, dtype=torch.long),
            "sequence": self.sequences[index],
            "n": self.n[index],
            "k": self.k[index],
            "mle": self.mle[index],
            "log_binom": self.log_binom[index]
        }

def make_loader(
    data: EMERGeDataset,
    indices: npt.NDArray[np.int64],
    batch_size: int,
    shuffle: bool = False,
    alpha: float | None = None,
    seed: int = 42
) -> torch.utils.data.DataLoader:
    """
    Constructs a DataLoader over a specified dataset partition with
    optional reproducible shuffling and frequency-tempered loss weights.
    """
    subset = torch.utils.data.Subset(data, indices.tolist())
    generator = torch.Generator()
    generator.manual_seed(seed)

    weights = None
    if alpha is not None:
        weights = torch.ones(len(data))
        weights[indices] = torch.from_numpy(
            frequency_tempered_weights(
                data.df["mle"].iloc[indices], alpha=alpha
            )
        )

    def _collate(items):
        batch = torch.utils.data.default_collate(items)
        if weights is not None:
            batch["loss_weight"] = weights[batch["row_idx"]]
        return batch

    return torch.utils.data.DataLoader(
        subset,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator,
        collate_fn=_collate
    )

def make_splits(
    data: EMERGeDataset,
    seed: int = 42,
    eval_size: float = 0.20
) -> Split:
    """
    Constructs a stratified training, validation, and test partition.
    """
    indices = np.arange(len(data), dtype=np.int64)
    strata = editing_strata(data.df["mle"])

    train, remain = train_test_split(
        indices,
        test_size=eval_size,
        stratify=strata,
        random_state=seed
    )

    test, val = train_test_split(
        remain,
        test_size=0.5,
        stratify=strata[remain],
        random_state=seed
    )

    return Split(train, val, test)

def make_stratified_kfolds(
    data: EMERGeDataset,
    seed: int = 42,
    val_size: float = 0.10,
    n_splits: int = 10
) -> list[Split]:
    """
    Constructs stratified outer test folds, each with a separate inner
    early-stopping validation partition. The validation fraction is
    defined relative to the full dataset.

    Every observation occurs in exactly one held-out test partition.
    """
    indices = np.arange(len(data), dtype=np.int64)
    strata = editing_strata(data.df["mle"])

    if n_splits < 2:
        raise ValueError("n_splits must be at least 2")
    if not 0 < val_size < 1 - 1 / n_splits:
        raise ValueError("Invalid validation fraction")
    _, counts = np.unique(strata, return_counts=True)
    if counts.min() < n_splits:
        raise ValueError("Insufficient examples per stratum")

    kfold = StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=seed
    )

    splits = []
    n_val = int(np.ceil(val_size * len(data)))

    for remain, test in kfold.split(indices, strata):
        train, val = train_test_split(
            remain,
            test_size=n_val,
            stratify=strata[remain],
            random_state=seed
        )

        splits.append(Split(train, val, test))

    return splits

def editing_strata(
    mle: pd.Series | np.ndarray,
    upper_bounds = (0.0, 0.02, 0.10, 0.40, 0.64)
) -> np.ndarray:
    """
    Assigns observed editing fractions to discrete strata defined by inclusive
    upper bounds. Returns integer stratum labels for stratified splitting and
    frequency-based weighting, with exact zeros assigned to a separate stratum.
    """
    values = np.asarray(mle, dtype=np.float64)
    if values.ndim != 1:
        raise ValueError("mle must be one-dimensional")
    if not np.isfinite(values).all():
        raise ValueError("mle must contain only finite values")
    if ((values < 0) | (values > 1)).any():
        raise ValueError("mle values must be between 0 and 1")

    return np.searchsorted(
        upper_bounds,
        values,
        side="left"
    )

def frequency_tempered_weights(
    mle: pd.Series | np.ndarray,
    upper_bounds = (0.0, 0.02, 0.10, 0.40, 0.64),
    alpha: float = 0.25
) -> np.ndarray:
    """
    Computes per-observation loss weights proportional to the population
    of the corresponding editing stratum raised to -alpha, normalized
    to unit mean.

    Alpha=0 gives uniform weighting; alpha=1 gives inverse-frequency
    weighting. Weights should be computed exclusively on training data.
    """
    if not 0 <= alpha <= 1:
        raise ValueError("alpha must be between 0 and 1")
    if alpha == 0:
        return np.ones(len(mle), dtype=np.float32)

    strata = editing_strata(mle, upper_bounds)
    if len(strata) == 0:
        return np.empty(0, dtype=np.float32)

    counts = np.bincount(
        strata,
        minlength=len(upper_bounds) + 1
    )
    weights = counts[strata].astype(np.float64) ** (-alpha)
    weights /= weights.mean()

    return weights.astype(np.float32)
