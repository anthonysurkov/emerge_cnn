import torch
from torch.utils.data import DataLoader
from pathlib import Path
from typing import Any
from pprint import pprint
import pandas as pd
import numpy as np
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    r2_score,
    mean_absolute_error,
    root_mean_squared_error
)
import argparse

from .truth import (
    EmergeDataset,
    EmergeCNNPaths,
    load_train_val,
    load_test,
    SPLITS_SEED
)
from .paths import DATA_DIR
from .model_blocks import ConvModelFramework
from .losses import betabinom_logprob
from .utils import load_model


def regression_r2_metrics(df: pd.DataFrame) -> dict[str, float]:
    """Score all rows, observed editing rows, and coverage-weighted all rows."""
    true = df["mle"].to_numpy(dtype=float)
    pred = df["pred_regressor"].to_numpy(dtype=float)
    weights = df["n"].to_numpy(dtype=float)
    editing = (df["k"] > 0).to_numpy()
    nan = float("nan")

    # Match baseline.regression._weighted_r2, including undefined constant targets.
    weighted_r2 = nan
    if len(true) > 1 and weights.sum() > 0:
        mean = np.average(true, weights=weights)
        ss_res = np.sum(weights * (true - pred) ** 2)
        ss_tot = np.sum(weights * (true - mean) ** 2)
        if ss_tot > 0:
            weighted_r2 = float(1 - ss_res / ss_tot)

    return {
        "r2_cond": r2_score(true[editing], pred[editing]) if editing.sum() > 1 else nan,
        "r2": r2_score(true, pred) if len(true) > 1 else nan,
        "weighted_r2": weighted_r2,
    }


def append_model_preds(
    model: ConvModelFramework,
    val_df: pd.DataFrame,
    val_loader: torch.utils.data.DataLoader,
    splits_seed: int = SPLITS_SEED
) -> None:
    device = next(model.parameters()).device

    outputs = {"nonzero_prob": [], "mu": []}
    with torch.inference_mode():
        for batch in val_loader:
            sequence = batch["sequence"].to(device)
            n = batch["n"].to(device)
            pred = model(sequence)

            bb_zero_prob = betabinom_logprob(
                k=torch.zeros_like(n),
                n=n,
                mu=pred["mu"],
                phi=pred["phi"]
            ).exp()
            pi = pred.get("pi")
            nonzero_prob = 1.0 - bb_zero_prob
            if pi is not None:
                nonzero_prob = (1.0 - pi) * nonzero_prob

            outputs["nonzero_prob"].append(nonzero_prob.cpu())
            outputs["mu"].append(pred["mu"].cpu())

    editing_prob = torch.cat(outputs["nonzero_prob"]).numpy()
    continuous_editing = torch.cat(outputs["mu"]).numpy()

    val_df.reset_index(drop=True, inplace=True)
    val_df["pred_classifier_score"] = editing_prob
    val_df["pred_classifier"] = editing_prob > 0.5
    val_df["pred_regressor"] = continuous_editing

def _get_val(
    paths: EmergeCNNPaths,
    splits_seed: int = SPLITS_SEED
) -> tuple[pd.DataFrame, torch.utils.data.DataLoader]:
    _, val_df = load_train_val(paths, seed=splits_seed)
    val_loader = DataLoader(
        EmergeDataset(val_df),
        batch_size=4096,
        shuffle=False
    )
    return val_df, val_loader

def _get_test(
    paths: EmergeCNNPaths,
    splits_seed: int = SPLITS_SEED
) -> tuple[pd.DataFrame, torch.utils.data.DataLoader]:
    test_df = load_test(paths, seed=splits_seed)
    test_loader = DataLoader(
        EmergeDataset(test_df),
        batch_size=4096,
        shuffle=False
    )
    return test_df, test_loader

def _append_editing_class(val_df: pd.DataFrame) -> None:
    val_df["editing_status"] = val_df["k"] > 0

def eval_model(
    model: ConvModelFramework,
    model_config: dict[str, Any],
    test_mode: bool = False,
    screen_name: str = "r255x",
    splits_seed: int = SPLITS_SEED
) -> dict[str, Any]:
    device = next(model.parameters()).device
    model.eval()

    paths = EmergeCNNPaths(screen_name=screen_name)
    if test_mode:
        val_df, val_loader = _get_test(paths=paths, splits_seed=splits_seed)
    else:
        val_df, val_loader = _get_val(paths=paths, splits_seed=splits_seed)

    append_model_preds(
        model=model,
        val_df=val_df,
        val_loader=val_loader,
        splits_seed=splits_seed
    )
    _append_editing_class(val_df)

    editing_rows = val_df["editing_status"]
    regress_y_true = val_df.loc[editing_rows, "mle"]
    regress_y_pred = val_df.loc[editing_rows, "pred_regressor"]
    class_y_true = val_df["editing_status"]
    class_y_score = val_df["pred_classifier_score"]
    class_y_pred = val_df["pred_classifier"]

    return ({
        "model_config": model_config,
        **regression_r2_metrics(val_df),
        "mae": mean_absolute_error(regress_y_true, regress_y_pred),
        "rmse": root_mean_squared_error(regress_y_true, regress_y_pred),
        "classification_target": "k > 0",
        "threshold": 0,
        "classifier_score_threshold": 0.5,
        "auroc": roc_auc_score(class_y_true, class_y_score),
        "auprc": average_precision_score(class_y_true, class_y_score),
        "accuracy": accuracy_score(class_y_true, class_y_pred),
        "f1": f1_score(class_y_true, class_y_pred, zero_division=0),
        "precision": precision_score(
            class_y_true,
            class_y_pred,
            zero_division=0
        ),
        "recall": recall_score(class_y_true, class_y_pred, zero_division=0)
    })

def eval_main(
    checkpoint_path: str,
    test_mode: bool = False
) -> dict[str, Any]:
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint does not exist: {checkpoint_path}")

    model, checkpoint = load_model(checkpoint_path=checkpoint_path)
    metadata = checkpoint["metadata"]
    data_config = metadata.get("data_config", {})
    return eval_model(
        model=model,
        model_config=metadata["model_config"],
        test_mode=test_mode,
        screen_name=data_config.get("screen_name", "r255x"),
        splits_seed=data_config.get("split_seed", SPLITS_SEED)
    )

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt-path", required=True, type=str)
    parser.add_argument("--test", action="store_true", default=False)
    args = parser.parse_args()
    if not Path(args.ckpt_path).exists():
        raise ValueError("not a valid path")
    statistics = eval_main(
        checkpoint_path = args.ckpt_path,
        test_mode = args.test
    )
    pprint(statistics)
