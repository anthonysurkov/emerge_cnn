from typing import Any

from pathlib import Path
from dataclasses import dataclass, asdict


nt_map = {"A": 0, "C": 1, "G": 2, "T": 3, "U": 3}


@dataclass
class ModelSpec:
    """Stores model hyperparameters."""
    preset_id: str
    conv_layers: tuple[tuple[int, int], ...] = ((32, 4), (128, 4))
    hidden_size: int = 32
    phi_init: float = 1.0 # population concentration parameter
    # dispersion = 1 / (1+phi)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class EMERGeModelHyperparams:
    """Holds hyperparameters for model composition and training."""
    seed: int
    alpha: float # governs inverse frequency weighting

    # Model
    model_spec: ModelSpec

    # Training
    max_epochs: int = 10000
    patience: int = 5
    min_delta: float = 1e-4
    learning_rate: float = 1e-3
    train_batch_size: int = 1024
    val_batch_size: int = 4096

    # Debug
    max_batches: int | None = None
