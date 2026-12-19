"""
Clustering.
Motif discovery from held-out EMERGe CNN attributions, using TF-MoDISco.
"""

from pathlib import Path

import numpy as np
from modiscolite.io import save_hdf5

from .attr import AttrResult
from .modisco import tfmodisco_forward_only


def cluster(
    result: AttrResult,
    outpath: Path,
    window_size: int = 6,
    flank_size: int = 2,
    max_seqlets: int = 5000,
    verbose: bool = True
) -> Path:
    """
    Clusters attribution-enriched sequence windows into positive and
    negative motifs using forward-only TF-MoDISco.
    Saves motif patterns in HDF5 format alongside a mapping from attribution
    indices to original dataset rows and fold identities.
    Returns the HDF5 output path.
    """
    ohe = result.one_hot
    hyp = result.hypothetical

    if ohe.ndim != 3 or ohe.shape[-1] != 4 or ohe.shape != hyp.shape:
        raise ValueError("Expected matching (N, L, 4) attribution arrays")

    n, length, _ = ohe.shape
    if n == 0 or len(result.row_idx) != n or len(result.fold_idx) != n:
        raise ValueError("Invalid attribution row alignment")
    if flank_size < 1:
        raise ValueError("flank_size must be at least 1")
    if not 1 <= window_size <= length:
        raise ValueError("Invalid sliding window size")
    if max_seqlets < 1:
        raise ValueError("max_seqlets must be positive")
    if not np.isfinite(ohe).all() or not np.isfinite(hyp).all():
        raise ValueError("Non-finite attribution inputs")

    # sequences are padded to hack modisco's minimum flank lengths
    padding = ((0, 0), (flank_size, flank_size), (0, 0))
    padded_ohe = np.pad(ohe, padding, constant_values=0.25)
    padded_hyp = np.pad(hyp, padding, constant_values=0.0)
    pattern_size = window_size + 2 * flank_size

    pos_patterns, neg_patterns = tfmodisco_forward_only(
        one_hot=padded_ohe,
        hypothetical_contribs=padded_hyp,
        sliding_window_size=window_size,
        flank_size=flank_size,
        trim_to_window_size=pattern_size,
        initial_flank_to_add=0,
        final_flank_to_add=0,
        max_seqlets_per_metacluster=max_seqlets,
        nearest_neighbors_to_compute=100,
        n_leiden_runs=2,
        verbose=verbose
    )

    outpath = Path(outpath)
    outpath.parent.mkdir(parents=True, exist_ok=True)
    save_hdf5(
        str(outpath),
        pos_patterns,
        neg_patterns,
        window_size=pattern_size
    )

    # Seqlet example_idx refers to the position in AttrResult, not the dataset.
    np.savez_compressed(
        outpath.with_suffix(".rows.npz"),
        row_idx=result.row_idx,
        fold_idx=result.fold_idx,
        flank_size=flank_size
    )

    return outpath
