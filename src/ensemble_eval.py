"""Evaluate fold checkpoints on their held-out rows; run from the repo root.

The fold count and split seed must match training. Older checkpoints do not
record these reliably, so the defaults match train_kfolds (10 folds, seed 42).
"""

import argparse
from pathlib import Path
from pprint import pprint
from typing import Any

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    mean_absolute_error,
    precision_score,
    recall_score,
    roc_auc_score,
    root_mean_squared_error,
)
from torch.utils.data import DataLoader

from .eval import append_model_preds, regression_r2_metrics
from .paths import DATA_DIR
from .training import fold_checkpoint_paths
from .truth import EmergeCNNPaths, EmergeDataset, SPLITS_SEED, load_stratified_kfolds
from .utils import load_model


def _metrics(df: pd.DataFrame) -> dict[str, Any]:
    editing = df["k"] > 0
    true = df.loc[editing, "mle"]
    pred = df.loc[editing, "pred_regressor"]
    score = df["pred_classifier_score"]
    label = df["pred_classifier"]
    nan = float("nan")
    return {
        "n_rows": len(df),
        "n_editing": int(editing.sum()),
        **regression_r2_metrics(df),
        "mae": mean_absolute_error(true, pred) if len(true) else nan,
        "rmse": root_mean_squared_error(true, pred) if len(true) else nan,
        "mae_all_rows": mean_absolute_error(df["mle"], df["pred_regressor"]),
        "rmse_all_rows": root_mean_squared_error(df["mle"], df["pred_regressor"]),
        "auroc": roc_auc_score(editing, score) if editing.nunique() == 2 else nan,
        "auprc": average_precision_score(editing, score) if editing.any() else nan,
        "accuracy": accuracy_score(editing, label),
        "f1": f1_score(editing, label, zero_division=0),
        "precision": precision_score(editing, label, zero_division=0),
        "recall": recall_score(editing, label, zero_division=0),
    }


def eval_kfolds(
    base_checkpoint_path: str | Path,
    *,
    n_splits: int = 10,
    splits_seed: int = SPLITS_SEED,
    screen_name: str | None = None,
    batch_size: int = 4096,
) -> dict[str, Any]:
    if n_splits < 2 or batch_size < 1:
        raise ValueError("n_splits must be at least 2 and batch_size must be positive")

    checkpoint_paths = fold_checkpoint_paths(base_checkpoint_path, n_splits)
    for path in checkpoint_paths:
        if not path.is_file():
            raise FileNotFoundError(f"Checkpoint does not exist: {path}")

    model, checkpoint = load_model(checkpoint_paths[0])
    if screen_name is None:
        screen_name = checkpoint["metadata"]["data_config"]["screen_name"]
    folds = load_stratified_kfolds(
        paths=EmergeCNNPaths(screen_name=screen_name),
        n_splits=n_splits,
        splits_seed=splits_seed,
    )
    per_fold = []
    predictions = []
    for fold_number, ((_, val_df), path) in enumerate(
        zip(folds, checkpoint_paths, strict=True), start=1
    ):
        if fold_number > 1:
            model, checkpoint = load_model(path)
        saved_screen = checkpoint.get("metadata", {}).get("data_config", {}).get("screen_name")
        if saved_screen is not None and saved_screen != screen_name:
            raise ValueError(f"{path} was trained on {saved_screen}, not {screen_name}")
        model.eval()
        val_df = val_df.copy()
        # append_model_preds resets the index, so retain the original row IDs.
        val_df["row_index"] = val_df.index
        val_loader = DataLoader(
            EmergeDataset(val_df), batch_size=batch_size, shuffle=False
        )
        append_model_preds(model, val_df, val_loader)
        per_fold.append({"fold": fold_number, "checkpoint": str(path), **_metrics(val_df)})
        predictions.append(val_df)
        del model, checkpoint

    oof = pd.concat(predictions, ignore_index=True).sort_values("row_index")
    if oof["row_index"].duplicated().any():
        raise ValueError("Validation folds contain overlapping rows")
    return {
        "screen_name": screen_name,
        "n_splits": n_splits,
        "splits_seed": splits_seed,
        "classification_target": "k > 0",
        "classifier_score_threshold": 0.5,
        "regression_target": "mle on rows where k > 0",
        "regression_target_all_rows": "mle on all rows (including k == 0)",
        "per_fold": per_fold,
        "pooled_oof": _metrics(oof),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ckpt-base", nargs="?", type=Path,
        default=DATA_DIR / "conv2-f1-32-k1-4-f2-128-k2-4-h-32-e198k.pt"
    )
    parser.add_argument("--screen-name", required=False, type=str)
    parser.add_argument("--n-splits", type=int, default=10)
    parser.add_argument("--splits-seed", type=int, default=SPLITS_SEED)
    parser.add_argument("--batch-size", type=int, default=4096)
    args = parser.parse_args()
    pprint(eval_kfolds(
        args.ckpt_base,
        n_splits=args.n_splits,
        splits_seed=args.splits_seed,
        screen_name=args.screen_name,
        batch_size=args.batch_size,
    ), sort_dicts=False)
