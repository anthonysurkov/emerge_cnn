from dataclasses import dataclass
from collections.abc import Sequence
from typing import Any
from itertools import product

import torch

"""
Deprecated: old model blocks and configurations used in architecture search.
"""

class DenseHeads(torch.nn.Module):
    def __init__(self, input_size: int):
        super().__init__()
        self.config = {"input_size": input_size}
        self.pi_head = torch.nn.Linear(input_size, 1) # classifier head
        self.mu_head = torch.nn.Linear(input_size, 1) # regressor head
        self.pi_activation = torch.nn.Sigmoid()
        self.mu_activation = torch.nn.Sigmoid()

    def forward(self, filters: torch.Tensor) -> dict:
        pi = self.pi_activation(self.pi_head(filters)).squeeze(-1)
        mu = self.mu_activation(self.mu_head(filters)).squeeze(-1)

        return {"pi": pi, "mu": mu}


class SharedHidden(torch.nn.Module):
    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()
        self.config = {
            "input_size": input_size,
            "hidden_size": hidden_size
        }
        self.hidden = torch.nn.Sequential(
            torch.nn.Linear(input_size, hidden_size),
            torch.nn.ReLU()
        )
        self.pi_head = torch.nn.Linear(hidden_size, 1)
        self.mu_head = torch.nn.Linear(hidden_size, 1)
        self.pi_activation = torch.nn.Sigmoid()
        self.mu_activation = torch.nn.Sigmoid()

    def forward(self, filters: torch.Tensor) -> dict:
        hidden = self.hidden(filters)

        pi = self.pi_activation(self.pi_head(hidden)).squeeze(-1)
        mu = self.mu_activation(self.mu_head(hidden)).squeeze(-1)

        return {"pi": pi, "mu": mu}


class SplitHidden(torch.nn.Module):
    def __init__(
        self,
        input_size: int,
        hidden_size_pi: int,
        hidden_size_mu: int
    ):
        super().__init__()
        self.config = {
            "input_size": input_size,
            "hidden_size_pi": hidden_size_pi,
            "hidden_size_mu": hidden_size_mu
        }

        self.hidden_pi = torch.nn.Sequential(
            torch.nn.Linear(input_size, hidden_size_pi),
            torch.nn.ReLU()
        )
        self.hidden_mu = torch.nn.Sequential(
            torch.nn.Linear(input_size, hidden_size_mu),
            torch.nn.ReLU()
        )
        self.pi_head = torch.nn.Linear(hidden_size_pi, 1)
        self.mu_head = torch.nn.Linear(hidden_size_mu, 1)
        self.pi_activation = torch.nn.Sigmoid()
        self.mu_activation = torch.nn.Sigmoid()

    def forward(self, filters: torch.Tensor) -> dict:
        hidden_pi = self.hidden_pi(filters)
        hidden_mu = self.hidden_mu(filters)

        pi = self.pi_activation(self.pi_head(hidden_pi)).squeeze(-1)
        mu = self.mu_activation(self.mu_head(hidden_mu)).squeeze(-1)

        return {"pi": pi, "mu": mu}


class TwoSharedHidden(torch.nn.Module):
    def __init__(
        self,
        input_size: int,
        hidden_size_one: int,
        hidden_size_two: int
    ):
        super().__init__()
        self.config = {
            "input_size": input_size,
            "hidden_size_one": hidden_size_one,
            "hidden_size_two": hidden_size_two
        }
        self.hidden_one = torch.nn.Sequential(
            torch.nn.Linear(input_size, hidden_size_one),
            torch.nn.ReLU()
        )
        self.hidden_two = torch.nn.Sequential(
            torch.nn.Linear(hidden_size_one, hidden_size_two),
            torch.nn.ReLU()
        )
        self.pi_head = torch.nn.Linear(hidden_size_two, 1)
        self.mu_head = torch.nn.Linear(hidden_size_two, 1)
        self.pi_activation = torch.nn.Sigmoid()
        self.mu_activation = torch.nn.Sigmoid()

    def forward(self, filters: torch.Tensor) -> dict:
        hidden_one = self.hidden_one(filters)
        hidden_two = self.hidden_two(hidden_one)

        pi = self.pi_activation(self.pi_head(hidden_two)).squeeze(-1)
        mu = self.mu_activation(self.mu_head(hidden_two)).squeeze(-1)

        return {"pi": pi, "mu": mu}


def serialize_head(spec) -> dict:
    if isinstance(spec, DirectHeadSpec):
        return {"type": "direct"}
    if isinstance(spec, OneHeadSpec):
        return {"type": "one", "hidden_size": spec.hidden_size}
    if isinstance(spec, SharedHeadSpec):
        return {"type": "shared", "hidden_size": spec.hidden_size}
    if isinstance(spec, SplitHeadSpec):
        return {
            "type": "split",
            "pi_hidden_size": spec.pi_hidden_size,
            "mu_hidden_size": spec.mu_hidden_size
        }

@dataclass(frozen=True)
class ConvLayerSpec:
    filters: int
    kernel_size: int

@dataclass(frozen=True)
class DirectHeadSpec:
    pass

@dataclass(frozen=True)
class OneHeadSpec:
    hidden_size: int

@dataclass(frozen=True)
class SharedHeadSpec:
    hidden_size: int

@dataclass(frozen=True)
class SplitHeadSpec:
    pi_hidden_size: int
    mu_hidden_size: int

HeadSpec = DirectHeadSpec | SharedHeadSpec | SplitHeadSpec | OneHeadSpec


# PRESETS

def config_conv2_sharedmlp(
    f1: int,
    k1: int,
    f2: int,
    k2: int,
    h: int
) -> ModelSpec:
    return ModelSpec(
        preset_id = f"conv2-f1-{f1}-k1-{k1}-f2-{f2}-k2-{k2}-sharedmlp-{h}",
        conv_layers=(
            ConvLayerSpec(filters=f1, kernel_size=k1),
            ConvLayerSpec(filters=f2, kernel_size=k2)
        ),
        heads=SharedHeadSpec(hidden_size=h)
    )

def scanconfig_conv2_sharedmlp(
    f1_range: list[int],
    k1_range: list[int],
    f2_range: list[int],
    k2_range: list[int],
    h_range: list[int]
) -> list[ModelSpec]:
    return [
        config_conv2_sharedmlp(f1, k1, f2, k2, h)
        for f1, k1, f2, k2, h
        in product(f1_range, k1_range, f2_range, k2_range, h_range)
    ]

def scanconfig_conv2_onehead(
    f1_range: list[int],
    k1_range: list[int],
    f2_range: list[int],
    k2_range: list[int],
    h_range: list[int]
) -> list[ModelSpec]:
    return [
        config_conv2_onehead(f1, k1, f2, k2, h)
        for f1, k1, f2, k2, h
        in product(f1_range, k1_range, f2_range, k2_range, h_range)
    ]


BASELINE_NUM_FILTERS = 32
BASELINE_KERNEL_SIZE = 7
def assemble_baseline_model() -> torch.nn.Module:
    return ConvModelFramework(
        encoder_block=OneHotFeats(),
        conv_block=OneLayerConv(
            num_filters=BASELINE_NUM_FILTERS,
            kernel_size=BASELINE_KERNEL_SIZE
        ),
        heads_block=DenseHeads(
            BASELINE_NUM_FILTERS * (SEQ_LENGTH - BASELINE_KERNEL_SIZE + 1)),
        phi_init=PHI_INIT
    )

from .model import OneHotFeats, TwoLayerConv, DenseHeads
TWOCONV_NUM_FILTERS_LAYER_ONE = 32
TWOCONV_NUM_FILTERS_LAYER_TWO = 128
TWOCONV_KERNEL_SIZE_LAYER_ONE = 3
TWOCONV_KERNEL_SIZE_LAYER_TWO = 6
def assemble_twoconv_model() -> torch.nn.Module:
    return ConvModelFramework(
        encoder_block=OneHotFeats(),
        conv_block=TwoLayerConv(
            num_filters_layer_one=TWOCONV_NUM_FILTERS_LAYER_ONE,
            num_filters_layer_two=TWOCONV_NUM_FILTERS_LAYER_TWO,
            kernel_size_layer_one=TWOCONV_KERNEL_SIZE_LAYER_ONE,
            kernel_size_layer_two=TWOCONV_KERNEL_SIZE_LAYER_TWO
        ),
        heads_block=DenseHeads(
            TWOCONV_NUM_FILTERS_LAYER_TWO
            * (SEQ_LENGTH
               - TWOCONV_KERNEL_SIZE_LAYER_ONE
               - TWOCONV_KERNEL_SIZE_LAYER_TWO
               + 2
            )
        ),
        phi_init=PHI_INIT
    )

from .model import OneHotFeats, OneLayerConv, SharedHidden
SHAREDHIDDEN_NUM_FILTERS = 64
SHAREDHIDDEN_KERNEL_SIZE = 6
SHAREDHIDDEN_HIDDEN_SIZE = 32
def assemble_sharedhidden_model() -> torch.nn.Module:
    return ConvModelFramework(
        encoder_block=OneHotFeats(),
        conv_block=OneLayerConv(
            num_filters=SHAREDHIDDEN_NUM_FILTERS,
            kernel_size=SHAREDHIDDEN_KERNEL_SIZE
        ),
        heads_block=SharedHidden(
            input_size=(
                SHAREDHIDDEN_NUM_FILTERS
                * (SEQ_LENGTH - SHAREDHIDDEN_KERNEL_SIZE + 1)
            ),
            hidden_size=SHAREDHIDDEN_HIDDEN_SIZE
        ),
        phi_init=PHI_INIT
    )

from .model import OneHotFeats, OneLayerConv, TwoSharedHidden
TWOSHAREDHIDDEN_NUM_FILTERS = 64
TWOSHAREDHIDDEN_KERNEL_SIZE = 6
TWOSHAREDHIDDEN_HIDDEN_ONE = 32
TWOSHAREDHIDDEN_HIDDEN_TWO = 32
def assemble_twosharedhidden_model() -> torch.nn.Module:
    return ConvModelFramework(
        encoder_block=OneHotFeats(),
        conv_block=OneLayerConv(
            num_filters=TWOSHAREDHIDDEN_NUM_FILTERS,
            kernel_size=TWOSHAREDHIDDEN_KERNEL_SIZE
        ),
        heads_block=TwoSharedHidden(
            input_size=(
                TWOSHAREDHIDDEN_NUM_FILTERS
                * (SEQ_LENGTH - TWOSHAREDHIDDEN_KERNEL_SIZE + 1)
            ),
            hidden_size_one=TWOSHAREDHIDDEN_HIDDEN_ONE,
            hidden_size_two=TWOSHAREDHIDDEN_HIDDEN_TWO
        ),
        phi_init=PHI_INIT
    )

from .model import OneHotFeats, OneLayerConv, SplitHidden
SPLITHIDDEN_NUM_FILTERS = 64
SPLITHIDDEN_KERNEL_SIZE = 6
SPLITHIDDEN_HIDDEN_SIZE_PI = 32
SPLITHIDDEN_HIDDEN_SIZE_MU = 32
def assemble_splithidden_model() -> torch.nn.Module:
    return ConvModelFramework(
        encoder_block=OneHotFeats(),
        conv_block=OneLayerConv(
            num_filters=SPLITHIDDEN_NUM_FILTERS,
            kernel_size=SPLITHIDDEN_KERNEL_SIZE
        ),
        heads_block=SplitHidden(
            input_size=(
                SPLITHIDDEN_NUM_FILTERS
                * (SEQ_LENGTH - SPLITHIDDEN_KERNEL_SIZE + 1)
            ),
            hidden_size_pi=SPLITHIDDEN_HIDDEN_SIZE_PI,
            hidden_size_mu=SPLITHIDDEN_HIDDEN_SIZE_MU
        ),
        phi_init=PHI_INIT
    )

from .model import OneHotFeats, TwoLayerConv, SharedHidden
TWOC_SHAREDH_NUM_FILTERS_LAYER_ONE = 16
TWOC_SHAREDH_NUM_FILTERS_LAYER_TWO = 64
TWOC_SHAREDH_KERNEL_SIZE_LAYER_ONE = 3
TWOC_SHAREDH_KERNEL_SIZE_LAYER_TWO = 4
TWOC_SHAREDH_HIDDEN_SIZE = 32
def assemble_twoconv_sharedhidden_model() -> torch.nn.Module:
    return ConvModelFramework(
        encoder_block=OneHotFeats(),
        conv_block=TwoLayerConv(
            num_filters_layer_one=TWOC_SHAREDH_NUM_FILTERS_LAYER_ONE,
            num_filters_layer_two=TWOC_SHAREDH_NUM_FILTERS_LAYER_TWO,
            kernel_size_layer_one=TWOC_SHAREDH_KERNEL_SIZE_LAYER_ONE,
            kernel_size_layer_two=TWOC_SHAREDH_KERNEL_SIZE_LAYER_TWO
        ),
        heads_block=SharedHidden(
            input_size=(
                TWOC_SHAREDH_NUM_FILTERS_LAYER_TWO
                * (SEQ_LENGTH
                   - TWOC_SHAREDH_KERNEL_SIZE_LAYER_ONE
                   - TWOC_SHAREDH_KERNEL_SIZE_LAYER_TWO
                   + 2
                )
            ),
            hidden_size=TWOC_SHAREDH_HIDDEN_SIZE
        ),
        phi_init=PHI_INIT
    )

