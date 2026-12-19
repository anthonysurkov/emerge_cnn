import copy
import math
import multiprocessing
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, TypeVar

import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from .losses import calculate_betabinom_loss
from .truth import (
    EmergeCNNPaths,
    EmergeDataset,
    frequency_tempered_weights,
    load_stratified_kfold,
    load_train_val,
    set_seed,
    SPLITS_SEED
)
from .model_blocks import ConvModelFramework
from .model_presets import ModelSpec, build_model
from .metadata import get_model_config, get_training_config, get_data_config
from .utils import get_device, train_val_loaders
from .truth import editing_strata

from sklearn.model_selection import train_test_split


TRAIN_BATCH_SIZE = 1024
VAL_BATCH_SIZE = 4096
TrainingResult = TypeVar("TrainingResult")


def _configure_training_worker(progress_lock) -> None:
    tqdm.set_lock(progress_lock)

def _validate_max_workers(max_workers: int) -> None:
    if max_workers < 1:
        raise ValueError("max_workers must be positive")

def _run_training_jobs_in_subprocesses(
    worker: Callable[..., TrainingResult],
    jobs: Sequence[tuple[Any, ...]],
    max_workers: int
) -> list[TrainingResult]:
    _validate_max_workers(max_workers)
    if not jobs:
        return []

    context = multiprocessing.get_context("spawn")
    progress_lock = context.RLock()
    with ProcessPoolExecutor(
        max_workers=max_workers,
        mp_context=context,
        initializer=_configure_training_worker,
        initargs=(progress_lock,)
    ) as executor:
        futures = [
            executor.submit(worker, *job, agent_id)
            for agent_id, job in enumerate(jobs, start=1)
        ]
        return [future.result() for future in futures]

def _train_spec(
    spec: ModelSpec,
    checkpoint_path: Path,
    alpha: float,
    agent_id: int
) -> int:
    label = f"agent {agent_id}"
    tqdm.write(f"[{label}] starting {spec.preset_id}")
    set_seed()
    training_history = train_model(
        model=build_model(spec=spec),
        checkpoint_path=checkpoint_path,
        alpha=alpha,
        progress_label=label,
        progress_position=agent_id - 1
    )
    tqdm.write(
        f"[{label}] finished {spec.preset_id} "
        f"after {len(training_history)} epochs"
    )
    return len(training_history)

def train_specs_in_subprocesses(
    specs: list[ModelSpec],
    checkpoint_paths: list[Path],
    alphas: list[float],
    max_workers: int
) -> list[int]:
    if not (len(specs) == len(checkpoint_paths) == len(alphas)):
        raise ValueError(
            "specs, checkpoint_paths, and alphas must have equal lengths"
        )
    if any(
        not math.isfinite(alpha) or not 0 <= alpha <= 1
        for alpha in alphas
    ):
        raise ValueError("alpha values must be finite and between 0 and 1")
    if len(set(checkpoint_paths)) != len(checkpoint_paths):
        raise ValueError("checkpoint_paths must be unique")

    jobs = list(zip(specs, checkpoint_paths, alphas, strict=True))
    return _run_training_jobs_in_subprocesses(
        worker=_train_spec,
        jobs=jobs,
        max_workers=max_workers
    )


def check_finite_gradients(model: torch.nn.Module) -> None:
    bad_params = []
    for name, param in model.named_parameters():
        if param.grad is None:
            continue
        if not torch.isfinite(param.grad).all().item():
            bad_params.append(name)
    if bad_params:
        names = ", ".join(bad_params)
        raise FloatingPointError(
            f"Non-finite gradients detected in: {names}"
        )

def train_one_epoch(
    model,
    train_loader: DataLoader,
    optimizer,
    max_batches = None,
    verbose = True,
    progress_label: str | None = None,
    progress_position: int = 0
) -> float:
    model.train()
    loss_total = 0.0
    loss_normalizer_total = 0.0

    device = next(model.parameters()).device
    progress = tqdm(
        train_loader,
        desc=(
            f"[{progress_label}] Training epoch"
            if progress_label
            else "Training epoch"
        ),
        unit=" batches",
        position=progress_position,
        disable=not verbose
    )
    for step, batch in enumerate(progress, start=1):
        batch = {
            name: tensor.to(device)
            for name, tensor in batch.items()
        }

        optimizer.zero_grad()
        forward = model(batch["sequence"])
        loss = calculate_betabinom_loss(
            batch["k"],
            batch["n"],
            forward.get("pi"),
            forward["mu"],
            forward["phi"],
            sample_weight=batch.get("loss_weight")
        )
        if not torch.isfinite(loss).item():
            raise FloatingPointError(
                f"Non-finite training loss at step {step}: {loss.item()}"
            )

        loss.backward()
        check_finite_gradients(model)
        optimizer.step()

        loss_weight = batch.get("loss_weight")
        loss_normalizer = (
            loss_weight.sum().item()
            if loss_weight is not None
            else batch["sequence"].shape[0]
        )
        loss_total += loss.item() * loss_normalizer
        loss_normalizer_total += loss_normalizer
        progress.set_postfix(
            loss=f"{loss_total / loss_normalizer_total:.4f}"
        )

        if max_batches is not None and step >= max_batches:
            break
    return loss_total / loss_normalizer_total

def val_one_epoch(
    model: torch.nn.Module,
    val_loader: torch.utils.data.DataLoader,
    verbose = True,
    progress_label: str | None = None,
    progress_position: int = 0
) -> float:
    model.eval()
    loss_total = 0.0
    example_total = 0

    device = next(model.parameters()).device
    progress = tqdm(
        val_loader,
        desc=(
            f"[{progress_label}] Validating epoch"
            if progress_label
            else "Validating epoch"
        ),
        unit=" batches",
        position=progress_position,
        disable=not verbose
    )
    with torch.no_grad():
        for batch in progress:
            batch = {
                name: tensor.to(device)
                for name, tensor in batch.items()
            }

            forward = model(batch["sequence"])
            loss = calculate_betabinom_loss(
                batch["k"],
                batch["n"],
                forward.get("pi"),
                forward["mu"],
                forward["phi"]
            )
            if not torch.isfinite(loss).item():
                raise FloatingPointError(
                    f"Non-finite validation loss: {loss.item()}"
                )

            batch_size = batch["sequence"].shape[0]
            loss_total += loss.item() * batch_size
            example_total += batch_size
            progress.set_postfix(loss=f"{loss_total / example_total:.4f}")

    return loss_total / example_total

def fit_model(
    model: torch.nn.Module,
    paths: EmergeCNNPaths,
    train_loader: torch.utils.data.DataLoader,
    val_loader: torch.utils.data.DataLoader,
    optimizer: torch.optim.Optimizer,
    alpha: float,
    seed: int = 42,
    max_epochs: int = 1000,
    checkpoint_path: str = "data/best_model.pt",
    patience: int = 5,
    min_delta: float = 1e-4,
    verbose: bool = True,
    progress_label: str | None = None,
    progress_position: int = 0
) -> list[dict]:
    best_val_loss = float("inf")
    epochs_without_improvement = 0
    history = []

    checkpoint_path = Path(checkpoint_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, max_epochs + 1):
        train_loss = train_one_epoch(
            model,
            train_loader,
            optimizer,
            verbose=verbose,
            progress_label=progress_label,
            progress_position=progress_position
        )
        val_loss = val_one_epoch(
            model,
            val_loader,
            verbose=verbose,
            progress_label=progress_label,
            progress_position=progress_position
        )
        phi = torch.nn.functional.softplus(model.phi_raw).item()
        psi = 1 / (phi + 1)
        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "concentration": phi,
            "overdispersion": psi
        })

        if val_loss < best_val_loss - min_delta:
            best_val_loss = val_loss
            epochs_without_improvement = 0

            metadata = {
                "model_config": get_model_config(model),
                "training_config": get_training_config(
                    optimizer=optimizer,
                    train_loader=train_loader,
                    val_loader=val_loader,
                    seed=seed,
                    max_epochs=max_epochs,
                    patience=patience,
                    min_delta=min_delta,
                    alpha=alpha,
                ),
                "data_config": get_data_config(
                    paths=paths,
                )
            }
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "train_loss": train_loss,
                "val_loss": val_loss,
                "history": history.copy(),
                "metadata": metadata,
                "concentration": phi,
                "overdispersion": psi,
                "torch_version": torch.__version__
                }, checkpoint_path
            )
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= patience:
            break

    checkpoint = torch.load(
        checkpoint_path,
        map_location=next(model.parameters()).device,
        weights_only=False
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    return history

def _train_model_on_split(
    model: ConvModelFramework,
    paths: EmergeCNNPaths,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    checkpoint_path: str | Path,
    alpha: float,
    max_epochs: int,
    patience: int,
    min_delta: float,
    seed: int,
    verbose: bool,
    progress_label: str | None,
    progress_position: int
) -> list[dict]:
    train_loader, val_loader = train_val_loaders(
        train_df=train_df,
        val_df=val_df,
        alpha=alpha,
        seed=seed
    )

    model.to(get_device())
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    return fit_model(
        model=model,
        paths=paths,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        seed=seed,
        max_epochs=max_epochs,
        checkpoint_path=checkpoint_path,
        patience=patience,
        min_delta=min_delta,
        alpha=alpha,
        verbose=verbose,
        progress_label=progress_label,
        progress_position=progress_position
    )

def train_model(
    model: ConvModelFramework,
    checkpoint_path: str | Path,
    alpha: float,
    max_epochs: int = 10000,
    patience: int = 5,
    min_delta: float = 1e-4,
    seed: int = 42,
    verbose: bool = True,
    progress_label: str | None = None,
    progress_position: int = 0
) -> list[dict]:
    paths = EmergeCNNPaths(screen_name="e198k_ad1")
    train_df, val_df = load_train_val(paths, seed=seed)
    return _train_model_on_split(
        model=model,
        paths=paths,
        train_df=train_df,
        val_df=val_df,
        checkpoint_path=checkpoint_path,
        alpha=alpha,
        max_epochs=max_epochs,
        patience=patience,
        min_delta=min_delta,
        seed=seed,
        verbose=verbose,
        progress_label=progress_label,
        progress_position=progress_position
    )

def _train_fold(
    model: ConvModelFramework,
    paths: EmergeCNNPaths,
    checkpoint_path: Path,
    fold_number: int,
    n_splits: int,
    splits_seed: int,
    alpha: float,
    max_epochs: int,
    patience: int,
    min_delta: float,
    seed: int,
    verbose: bool,
    agent_id: int
) -> list[dict]:
    label = f"agent {agent_id}"
    tqdm.write(f"[{label}] starting fold {fold_number}")
    set_seed(seed)
    model = copy.deepcopy(model)
    train_df, test_df = load_stratified_kfold(
        paths=paths,
        fold_number=fold_number,
        n_splits=n_splits,
        splits_seed=splits_seed
    )
    train_df, val_df = train_test_split(
        train_df,
        test_size=1/9,
        stratify=editing_strata(train_df["mle"]),
        random_state=seed
    )
    history = _train_model_on_split(
        model=model,
        paths=paths,
        train_df=train_df,
        val_df=val_df,
        checkpoint_path=checkpoint_path,
        alpha=alpha,
        max_epochs=max_epochs,
        patience=patience,
        min_delta=min_delta,
        seed=seed,
        verbose=verbose,
        progress_label=label,
        progress_position=agent_id - 1
    )
    tqdm.write(
        f"[{label}] finished fold {fold_number} after {len(history)} epochs"
    )
    return history

def fold_checkpoint_paths(
    checkpoint_path: str | Path,
    n_splits: int
) -> list[Path]:
    path = Path(checkpoint_path)
    return [
        path.with_name(f"{path.stem}-fold-{fold_number}{path.suffix}")
        for fold_number in range(1, n_splits + 1)
    ]

def train_kfolds(
    model: ConvModelFramework,
    checkpoint_path: str | Path,
    alpha: float,
    n_splits: int = 10,
    max_epochs: int = 10000,
    patience: int = 5,
    min_delta: float = 1e-4,
    seed: int = 42,
    verbose: bool = True,
    max_workers: int = 5
) -> list[list[dict]]:
    _validate_max_workers(max_workers)
    if n_splits < 2:
        raise ValueError("n_splits must be at least 2")
    if not math.isfinite(alpha) or not 0 <= alpha <= 1:
        raise ValueError("alpha must be finite and between 0 and 1")

    worker_model = copy.deepcopy(model).cpu()
    paths = EmergeCNNPaths(screen_name="r255x")
    checkpoint_paths = fold_checkpoint_paths(checkpoint_path, n_splits)
    jobs = [
        (
            worker_model,
            paths,
            fold_checkpoint_path,
            fold_number,
            n_splits,
            SPLITS_SEED,
            alpha,
            max_epochs,
            patience,
            min_delta,
            seed,
            verbose
        )
        for fold_number, fold_checkpoint_path in enumerate(
            checkpoint_paths,
            start=1
        )
    ]
    if max_workers == 1:
        return [_train_fold(*job, agent_id=1) for job in jobs]

    return _run_training_jobs_in_subprocesses(
        worker=_train_fold,
        jobs=jobs,
        max_workers=max_workers
    )
