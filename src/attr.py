"""
Attribution.
DeepLIFT-based interpretation of EMERGe CNN predictions. Computes
and pools nucleotide-level attributions across held-out dataset
partitions for downstream motif discovery and visualization.
"""

from pathlib import Path
from dataclasses import dataclass
from collections.abc import Sequence

import torch
import numpy as np
import numpy.typing as npt
from captum.attr import DeepLift

from .truth import EMERGeDataset, make_loader
from .model import EMERGeConvModel
from .cache import load_model, get_splits_uid, load_ckpt_splits
from .utils import get_device


class AttrModel(torch.nn.Module):
    """
    Wraps an EMERGe CNN for gradient-based attribution. Bypasses the
    integer-to-one-hot encoder to accept continuous nucleotide features.
    """
    def __init__(self, cnn: EMERGeConvModel, output_name: str):
        super().__init__()
        self.model = cnn
        self.output_name = output_name

    def forward(self, one_hot: torch.Tensor) -> torch.Tensor:
        features = self.model.conv_block(one_hot)
        outputs = self.model.heads_block(features)
        return outputs[self.output_name]


@dataclass
class AttrResult:
    """Holds row-aligned, held-out DeepLIFT attribution results."""
    row_idx: npt.NDArray[np.int64]
    fold_idx: npt.NDArray[np.int64]
    one_hot: npt.NDArray[np.float32]      # (N, L, 4)
    hypothetical: npt.NDArray[np.float32] # (N, L, 4)

    @property
    def contributions(self) -> npt.NDArray[np.float32]:
        """Returns contributions projected onto observed nucleotides."""
        return self.one_hot * self.hypothetical


def hypothetical_contributions(
    multipliers: tuple[torch.Tensor, ...],
    inputs: tuple[torch.Tensor, ...],
    baselines: tuple[torch.Tensor, ...]
) -> tuple[torch.Tensor, ...]:
    """
    Computes hypothetical contribution scores for each possible
    nucleotide at each position relative to the reference distribution,
    using DeepLIFT multipliers obtained from observed sequences.
    The reference distribution assigns equal probability (0.25) to
    each nucleotide.
    """
    del inputs # inputs needed by Captum in fxn signature, but we don't use them

    hyp = []
    for multiplier, baseline in zip(multipliers, baselines):
        baseline_contrib = (multiplier * baseline).sum(
            dim=1,
            keepdim=True
        )
        hyp.append(multiplier - baseline_contrib)

    return tuple(hyp)

def _check_deeplift_convergence(
    deep_lift: DeepLift,
    one_hot: torch.Tensor,
    baseline: torch.Tensor,
    hyp_contribs: torch.Tensor,
    atol: float = 1e-5
) -> None:
    """
    Verifies DeepLIFT completeness by comparing summed contributions against
    the difference between model predictions for the sequence and its baseline.
    Raises RuntimeError if the absolute convergence delta is non-finite or
    exceeds the tolerance.
    """
    # Captum cannot compute a meaningful completeness delta by summing all four
    # hypothetical-base scores. Select the observed base at each position first,
    # matching the contribution scores that TF-MoDISco constructs internally.
    observed_contribs = one_hot * hyp_contribs
    delta = deep_lift.compute_convergence_delta(
        attributions=observed_contribs,
        start_point=baseline,
        end_point=one_hot
    )
    if not torch.isfinite(delta).all():
        raise RuntimeError(
            "DeepLIFT convergence delta contains non-finite values"
        )

    abs_delta = delta.abs()
    failures = abs_delta > atol
    if failures.any():
        raise RuntimeError(
            "DeepLIFT convergence delta exceeded "
            f"{atol:g} for {int(failures.sum().item())} of {delta.numel()} "
            f"examples (max absolute delta {abs_delta.max().item():.6g})"
        )

def get_deeplift_scores(
    model: EMERGeConvModel,
    sequences: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Computes one-hot representations and hypothetical DeepLIFT
    contributions to predicted editing efficiency against a uniform
    nucleotide baseline.
    Returns tensors of shape (N, L, 4).
    """
    model.eval()

    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype

    one_hot = (
        model.encoder_block(sequences.to(device))
        .to(dtype=dtype)
        .detach()
        .requires_grad_(True)
    )

    baseline = torch.full_like(one_hot, 0.25)

    attr_model = AttrModel(model, output_name="mu").eval()
    deep_lift = DeepLift(attr_model)

    hyp_contribs = deep_lift.attribute(
        inputs=one_hot,
        baselines=baseline,
        custom_attribution_func=hypothetical_contributions
    )

    _check_deeplift_convergence(
        deep_lift=deep_lift,
        one_hot=one_hot,
        baseline=baseline,
        hyp_contribs=hyp_contribs
    )

    return (
        one_hot.transpose(1, 2),
        hyp_contribs.transpose(1, 2)
    )

def attribute(
    data: EMERGeDataset,
    checkpoint_paths: Sequence[Path],
    batch_size: int = 1024
) -> AttrResult:
    """
    Computes and pools DeepLIFT attributions across held-out test
    partitions associated with the supplied checkpoints.
    """
    splits = load_ckpt_splits(checkpoint_paths)
    split_uid = get_splits_uid(data, splits)

    device = get_device()
    sequence_length = data.sequences.shape[1]
    shape = (len(data), sequence_length, 4)

    ohe = torch.empty(shape, dtype=torch.float32)
    hyp_contribs = torch.empty(shape, dtype=torch.float32)
    fold_idx = torch.full((len(data),), -1, dtype=torch.long)

    attributed = torch.zeros(len(data), dtype=torch.bool)
    expected = torch.zeros(len(data), dtype=torch.bool)

    for split in splits:
        expected[split.test_idx] = True

    for checkpoint_path in checkpoint_paths:
        model, ckpt = load_model(checkpoint_path, device)

        if ckpt["split_uid"] != split_uid:
            raise ValueError(f"split UID mismatch: {checkpoint_path}")
        fold = ckpt["fold"]
        if not 0 <= fold < len(splits):
            raise ValueError(f"Invalid checkpoint fold: {fold}")

        tester = make_loader(
            data,
            splits[fold].test_idx,
            batch_size=batch_size,
            shuffle=False
        )

        for batch in tester:
            row_idx = batch["row_idx"]

            if attributed[row_idx].any():
                raise RuntimeError("Duplicate attribution")

            fold_ohe, fold_hyp = get_deeplift_scores(
                model=model,
                sequences=batch["sequence"]
            )

            ohe[row_idx] = fold_ohe.detach().cpu()
            hyp_contribs[row_idx] = fold_hyp.detach().cpu()
            fold_idx[row_idx] = fold
            attributed[row_idx] = True

    if not torch.equal(attributed, expected):
        missing = (expected & ~attributed).sum().item()
        unexpected = (attributed & ~expected).sum().item()
        raise RuntimeError(
            f"Missing {missing}, unexpected {unexpected} attributions"
        )

    return AttrResult(
        row_idx=torch.where(attributed)[0].numpy(),
        fold_idx=fold_idx[attributed].numpy(),
        one_hot=ohe[attributed].numpy(),
        hypothetical=hyp_contribs[attributed].numpy()
    )

def load_attributions(path: Path) -> AttrResult:
    """Reconstructs a cached AttrResult from a compressed NumPy archive."""
    with np.load(path, allow_pickle=False) as archive:
        return AttrResult(
            row_idx=archive["row_idx"],
            fold_idx=archive["fold_idx"],
            one_hot=archive["one_hot"],
            hypothetical=archive["hypothetical"]
        )
