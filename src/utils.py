"""
Utilities for computational device selection and random seed
initialization across the EMERGe analysis pipeline.
"""

import random
import os

import torch
import numpy as np


def get_device() -> torch.device:
    """
    Selects the computational device, prioritizing CUDA, MPS, and CPU
    in that order.
    """
    return torch.device(
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available()
        else "cpu"
    )

def set_seed(seed: int = 42) -> None:
    """
    Initializes Python, NumPy, and PyTorch random number generators
    to improve reproducibility across training runs.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
