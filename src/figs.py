from pathlib import Path
import argparse

import numpy as np
import matplotlib.pyplot as plt

from .attr import AttrResult, load_attributions


def plot_global_attr(result: AttrResult):
    signed = result.hypothetical.mean(axis=0).T  # (4, L)

    importance = np.abs(
        result.contributions.sum(axis=-1)
    ).mean(axis=0)  # (L,)

    positions = np.arange(1, len(importance) + 1)
    limit = np.abs(signed).max()

    fig, axes = plt.subplots(2, 1, figsize=(10, 5))

    im = axes[0].imshow(
        signed,
        cmap="RdBu_r",
        vmin=-limit,
        vmax=limit,
        aspect="auto"
    )

    axes[0].set_yticks(range(4), list("ACGU"))
    axes[0].set_xticks(positions - 1, positions)
    fig.colorbar(im, ax=axes[0], label="Mean contribution")

    axes[1].bar(positions, importance)
    axes[1].set_xlabel("Guide position (5′ → 3′)")
    axes[1].set_ylabel("Mean absolute contribution")

    fig.tight_layout()
    return fig

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate iEMERGe figures")
    parser.add_argument("attributions", type=Path)
    parser.add_argument("--outdir", type=Path)
    args = parser.parse_args()

    outdir = args.outdir or args.attributions.parent
    outdir.mkdir(parents=True, exist_ok=True)

    result = load_attributions(args.attributions)

    fig = plot_global_attr(result)
    fig.savefig(outdir / "global_attr.png", dpi=300)
    plt.close(fig)
