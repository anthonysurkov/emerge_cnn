import matplotlib.pyplot as plt
import numpy as np

from .attr import AttrResult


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
