"""
Caching.
Persistence and retrieval of EMERGe training artifacts, including
dataset partitions, model checkpoints, and training histories.
Provides deterministic identifiers to associate checkpoints with
their corresponding datasets and splits.
"""

from pathlib import Path
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import asdict
from uuid import uuid5, NAMESPACE_URL

import json
import torch
import pandas as pd
import numpy as np

from .paths import CACHE_DIR
from .truth import EMERGeDataset, Split
from .model import build_model, EMERGeConvModel
from .config import EMERGeModelHyperparams, ModelSpec


def generate_uid(*values) -> str:
    """Generates a deterministic ID from JSON-serializable values."""
    name = json.dumps(values, sort_keys=True, separators=(",", ":"))
    return str(uuid5(NAMESPACE_URL, name))

def dataset_uid(data: EMERGeDataset) -> str:
    """Generates a UID for a dataset, including row ordering information."""
    return generate_uid(
        data.df[["5to3", "k", "n", "mle"]].to_csv(index=False)
    )

def get_splits_uid(data: EMERGeDataset, splits: list[Split]) -> str:
    """Generates a deterministic UID from a dataset and its split indices."""
    return generate_uid(
        dataset_uid(data),
        [
            {
                "train": split.train_idx.tolist(),
                "val": split.val_idx.tolist(),
                "test": split.test_idx.tolist()
            }
            for split in splits
        ]
    )

def save_splits(uid: str, splits: list[Split]) -> None:
    """Persists training, validation, and test indices across all folds."""
    path = CACHE_DIR / "splits" / f"{uid}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)

    arrays = {"n_folds": len(splits)}

    for i, split in enumerate(splits):
        arrays[f"train_{i}"] = split.train_idx
        arrays[f"val_{i}"] = split.val_idx
        arrays[f"test_{i}"] = split.test_idx

    np.savez_compressed(path, **arrays)

def load_splits(uid: str) -> list[Split]:
    """Reconstructs cached dataset partitions associated with a split UID."""
    path = CACHE_DIR / "splits" / f"{uid}.npz"

    with np.load(path, allow_pickle=False) as archive:
        return [
            Split(
                archive[f"train_{i}"],
                archive[f"val_{i}"],
                archive[f"test_{i}"]
            )
            for i in range(int(archive["n_folds"]))
        ]

def save_ckpt(
    path: Path,
    model_state: OrderedDict,
    best_epoch: int,
    parameters: EMERGeModelHyperparams,
    history: list[dict],
    split_uid: str,
    fold: int,
    sequence_length: int
) -> None:
    """
    Persists model weights, architecture and training hyperparameters,
    training history, best epoch, and metadata identifying the
    corresponding dataset partition.
    """
    path.parent.mkdir(parents=True, exist_ok=True)

    torch.save(
        {
            "model_state_dict": model_state,
            "parameters": asdict(parameters),
            "history": history,
            "split_uid": split_uid,
            "fold": fold,
            "sequence_length": sequence_length,
            "best_epoch": best_epoch
        },
        path
    )

def load_ckpt(path: Path) -> dict:
    """Loads a checkpoint onto CPU without reconstructing the model."""
    return torch.load(path, map_location="cpu", weights_only=True)

def load_ckpt_splits(
    checkpoint_paths: Sequence[Path]
) -> list[Split]:
    """Retrieves dataset partitions referenced by the first checkpoint."""
    if not checkpoint_paths:
        raise ValueError("No checkpoints provided")

    checkpoint = load_ckpt(checkpoint_paths[0])
    return load_splits(checkpoint["split_uid"])

def load_model(
    path: Path,
    device: torch.device
) -> tuple[EMERGeConvModel, dict]:
    """
    Reconstructs a trained model from its checkpoint and transfers
    it to the specified device.
    Returns the model and checkpoint metadata.
    """
    checkpoint = load_ckpt(path)
    spec = ModelSpec(**checkpoint["parameters"]["model_spec"])
    model = build_model(spec, checkpoint["sequence_length"])
    model.load_state_dict(checkpoint["model_state_dict"])
    return model.to(device), checkpoint
