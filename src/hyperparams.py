import math
from dataclasses import replace
from pprint import pprint
from typing import Any

import torch

from .truth import set_seed
from .training import train_specs_in_subprocesses, train_kfolds
from .model_blocks import ConvModelFramework
from .model_presets import (
    ModelSpec,
    scanconfig_conv2_sharedmlp,
    scanconfig_conv2_onehead,
)
from .eval import eval_main
from .paths import DATA_DIR
from .utils import load_model


def _scan_specs(
    specs: list[ModelSpec],
    alpha_range: list[float],
    max_workers: int,
) -> list[dict[str, Any]]:
    alphas = [float(alpha) for alpha in alpha_range]
    if not alphas:
        raise ValueError("alpha_range must not be empty")
    if any(
        not math.isfinite(alpha) or not 0 <= alpha <= 1
        for alpha in alphas
    ):
        raise ValueError("alpha values must be finite and between 0 and 1")
    if len(set(alphas)) != len(alphas):
        raise ValueError("alpha_range must not contain duplicates")

    runs = [
        (
            replace(
                spec,
                preset_id=f"{spec.preset_id}-alpha-{alpha!r}",
            ),
            alpha,
        )
        for spec in specs
        for alpha in alphas
    ]
    run_specs = [spec for spec, _ in runs]
    run_alphas = [alpha for _, alpha in runs]
    checkpoint_paths = [
        DATA_DIR / f"{spec.preset_id}.pt"
        for spec in run_specs
    ]
    if len(set(checkpoint_paths)) != len(checkpoint_paths):
        raise ValueError("scan generates duplicate checkpoint paths")

    epochs_trained = train_specs_in_subprocesses(
        specs=run_specs,
        checkpoint_paths=checkpoint_paths,
        alphas=run_alphas,
        max_workers=max_workers,
    )

    eval_results = []
    for spec, alpha, checkpoint_path, epochs in zip(
        run_specs,
        run_alphas,
        checkpoint_paths,
        epochs_trained,
        strict=True,
    ):
        statistics = dict(eval_main(checkpoint_path=checkpoint_path))
        statistics["preset_id"] = spec.preset_id
        statistics["alpha"] = alpha
        statistics["epochs_trained"] = epochs
        eval_results.append(statistics)

    return eval_results


def scan_conv2_onehead(
    f1_range: list[int],
    k1_range: list[int],
    f2_range: list[int],
    k2_range: list[int],
    h_range: list[int],
    alpha_range: list[float],
    *,
    max_workers: int = 2
) -> list[dict[str, Any]]:
    specs = scanconfig_conv2_onehead(
        f1_range,
        k1_range,
        f2_range,
        k2_range,
        h_range
    )
    return _scan_specs(
        specs=specs,
        alpha_range=alpha_range,
        max_workers=max_workers,
    )

def scan_conv2_sharedmlp(
    f1_range: list[int],
    k1_range: list[int],
    f2_range: list[int],
    k2_range: list[int],
    h_range: list[int],
    alpha_range: list[float],
    *,
    max_workers: int = 2
) -> list[dict[str, Any]]:
    specs = scanconfig_conv2_sharedmlp(
        f1_range,
        k1_range,
        f2_range,
        k2_range,
        h_range
    )
    return _scan_specs(
        specs=specs,
        alpha_range=alpha_range,
        max_workers=max_workers,
    )

def _reset_params(module) -> None:
    if hasattr(module, "reset_parameters"):
        module.reset_parameters()

def _reset_model(
    model: ConvModelFramework,
    phi_raw_init: float = 1.0
) -> None:
    model.apply(_reset_params)
    with torch.no_grad():
        model.phi_raw.fill_(phi_raw_init)

def main():
    set_seed()

    checkpoint_path = (
        "data/conv2-f1-32-k1-4-f2-128-k2-4-onehead-32-alpha-0.25.pt"
    )
    model, checkpoint = load_model(checkpoint_path)
    _reset_model(model)

    results = train_kfolds(
        model=model,
        checkpoint_path=(
            "data/"
            "eval_conv2-f1-32-k1-4-f2-128-k2-4-"
            "onehead-32-alpha-0.25.pt"
        ),
        alpha=0.25
    )

    pprint(results)


if __name__ == "__main__":
    main()
