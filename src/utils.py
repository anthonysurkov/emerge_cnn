import random
import os

import torch
import numpy as np


def get_device() -> torch.device:
    override = os.environ.get("CNN_DEVICE")
    if override:
        return torch.device(override)

    return torch.device(
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available()
        else "cpu"
    )

def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
