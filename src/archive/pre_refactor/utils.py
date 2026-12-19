import inspect
import os
from typing import Any
from pathlib import Path

import pandas as pd
import torch

from . import model_blocks as model
from .truth import EmergeDataset, frequency_tempered_weights


TRAIN_BATCH_SIZE = 1024
VAL_BATCH_SIZE = 4096


def _resolve_module_class(name: str) -> type[torch.nn.Module]:
    cls = getattr(model, name, None)

    if not isinstance(cls, type) or not issubclass(cls, torch.nn.Module):
        raise TypeError(f"{name!r} is not a torch module class")

    return cls

def _upgrade_legacy_checkpoint(checkpoint: dict[str, Any]) -> dict[str, Any]:
    """Translate old convolution names without modifying the saved checkpoint."""
    config = checkpoint["metadata"]["model_config"]
    legacy_layers = {
        "OneLayerConv": ("layer",),
        "TwoLayerConv": ("layer_one", "layer_two"),
    }.get(config["conv_class"])
    if legacy_layers is None:
        return checkpoint

    state_dict = checkpoint["model_state_dict"].copy()
    layers = []
    for index, name in enumerate(legacy_layers):
        old_prefix = f"conv_block.{name}."
        new_prefix = f"conv_block.convolutions.{index}."
        weight = state_dict[old_prefix + "weight"]
        if index == 0:
            in_channels = weight.shape[1]
        layers.append((weight.shape[0], weight.shape[2]))
        for key in list(state_dict):
            if key.startswith(old_prefix):
                new_key = new_prefix + key[len(old_prefix):]
                if new_key in state_dict:
                    raise ValueError(f"Conflicting checkpoint parameter: {new_key}")
                state_dict[new_key] = state_dict.pop(key)

    config = {
        **config,
        "conv_class": "ConvStack",
        "convolution": {"in_channels": in_channels, "layers": layers},
    }
    return {
        **checkpoint,
        "metadata": {**checkpoint["metadata"], "model_config": config},
        "model_state_dict": state_dict,
    }


def _get_model_blocks(checkpoint: dict[str, Any]) -> dict[str, Any]:
    config = checkpoint["metadata"]["model_config"]
    state_dict = checkpoint["model_state_dict"]

    encoder_class = _resolve_module_class(config["encoder_class"])
    conv_class = _resolve_module_class(config["conv_class"])
    heads_class = _resolve_module_class(config["heads_class"])

    if config["conv_class"] == "ConvStack":
        convolution = config["convolution"]
        conv_kwargs = {
            "in_channels": convolution["in_channels"],
            "layers": tuple(map(tuple, convolution["layers"])),
        }
    else:
        raise TypeError(
            f"Unsupported convolution block {config['conv_class']!r}"
        )

    heads_signature = inspect.signature(heads_class)
    heads_kwargs = {
        name: value
        for name, value in config["heads"].items()
        if name in heads_signature.parameters
    }

    return {
        "encoder_block": encoder_class(),
        "conv_block": conv_class(**conv_kwargs),
        "heads_block": heads_class(**heads_kwargs),
        "phi_init": state_dict["phi_raw"].item(),
    }

def model_from_checkpoint(
    checkpoint: dict[str, Any]
) -> model.ConvModelFramework:
    checkpoint = _upgrade_legacy_checkpoint(checkpoint)
    config = checkpoint["metadata"]["model_config"]
    model_class = _resolve_module_class(config["model_class"])

    if not issubclass(model_class, model.ConvModelFramework):
        raise TypeError(
            f"Unsupported model framework {config['model_class']!r}"
        )

    cnn = model_class(**_get_model_blocks(checkpoint))
    cnn.load_state_dict(checkpoint["model_state_dict"])
    return cnn

def get_device() -> torch.device:
    override = os.environ.get("CNN_DEVICE")
    if override:
        return torch.device(override)

    return torch.device(
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available()
        else "cpu"
    )

def load_model(
    checkpoint_path: str | Path
) -> tuple[model.ConvModelFramework, dict[str, Any]]:
    device = get_device()

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False
    )

    model = model_from_checkpoint(checkpoint)
    model.to(device)

    return model, checkpoint

def train_val_loaders(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    alpha: float,
    seed: int
) -> tuple[torch.utils.data.DataLoader, torch.utils.data.DataLoader]:
    generator = torch.Generator()
    generator.manual_seed(seed)
    train_loss_wt = frequency_tempered_weights(
        train_df["mle"],
        power=alpha
    )
    train_data = EmergeDataset(
        df=train_df,
        loss_weights=train_loss_wt
    )
    val_data = EmergeDataset(df=val_df)
    train_loader = torch.utils.data.DataLoader(
        train_data,
        batch_size=TRAIN_BATCH_SIZE,
        shuffle=True,
        generator=generator
    )
    val_loader = torch.utils.data.DataLoader(
        val_data,
        batch_size=VAL_BATCH_SIZE,
        shuffle=False
    )
    return train_loader, val_loader
