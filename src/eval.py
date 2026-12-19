from pathlib import Path
from dataclasses import dataclass
from collections.abc import Sequence

import torch
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score

from .model import EMERGeConvModel
from .truth import EMERGeDataset, make_loader
from .cache import load_ckpt_splits, get_splits_uid, load_model
from .utils import get_device


@dataclass
class ModelMetrics:
    """Holds evaluation metrics."""
    r2: float   # R^2
    r2_w: float # weighted R^2


def predict(
    model: EMERGeConvModel,
    tester: torch.utils.data.DataLoader
) -> pd.DataFrame:
    model.eval()
    device = next(model.parameters()).device
    predictions = []

    with torch.inference_mode():
        for batch in tester:
            outputs = model(batch["sequence"].to(device))

            predictions.append(pd.DataFrame({
                "row_idx": batch["row_idx"].numpy(),
                "k": batch["k"].numpy(),
                "n": batch["n"].numpy(),
                "mle": batch["mle"].numpy(),
                "mu": outputs["mu"].cpu().numpy()
            }))

    return pd.concat(predictions, ignore_index=True)

def save_predictions(predictions: pd.DataFrame, path: Path) -> None:
    predictions.to_csv(path, index=False)

def load_predictions(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)

def metrics(predictions: pd.DataFrame) -> ModelMetrics:
    return ModelMetrics(
        r2=r2_score(predictions["mle"], predictions["mu"]),
        r2_w=r2_score(
            predictions["mle"],
            predictions["mu"],
            sample_weight=predictions["n"]
        )
    )

def evaluate(
    data: EMERGeDataset,
    checkpoint_paths: Sequence[Path],
    batch_size: int = 4096
) -> tuple[pd.DataFrame, ModelMetrics]:
    splits = load_ckpt_splits(checkpoint_paths)
    split_uid = get_splits_uid(data, splits)
    device = get_device()

    predictions = []

    for checkpoint_path in checkpoint_paths:
        model, ckpt = load_model(checkpoint_path, device)

        if ckpt["split_uid"] != split_uid:
            raise ValueError(f"Split UID mismatch: {checkpoint_path}")

        fold = ckpt["fold"]
        if not 0 <= fold < len(splits):
            raise ValueError(f"Invalid checkpoint fold: {fold}")

        tester = make_loader(
            data,
            splits[fold].test_idx,
            batch_size=batch_size,
            shuffle=False
        )

        fold_predictions = predict(model, tester)
        fold_predictions["fold_idx"] = fold
        predictions.append(fold_predictions)

    pooled = (
        pd.concat(predictions, ignore_index=True)
        .sort_values("row_idx")
        .reset_index(drop=True)
    )

    expected = np.sort(np.concatenate([
        split.test_idx for split in splits
    ]))

    if not pooled["row_idx"].is_unique:
        raise RuntimeError("Duplicate predictions")

    if not np.array_equal(pooled["row_idx"].to_numpy(), expected):
        raise RuntimeError("Held-out prediction coverage mismatch")

    return pooled, metrics(pooled)
