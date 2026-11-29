"""What the network's input looks like: MNIST digits turned into spike trains (Stuck et al. 2025, §3.8).

AI DISCLOSURE: this script was written by Claude Opus, from a design discussion with Brian Luther.

For a few digits it shows each stage of the input pipeline, one row per digit:

    1. the image as loaded                        data.mnist_loaders            intensities 0..1
    2. the firing rate of each pixel              encoders.pixels_to_rates      Hz, 20..200
    3. the spikes over one 100 ms sample          encoders.poisson_spikes       0/1, (100 steps, 784 pixels)
    4. the spike count of each pixel, as an image                               what 100 ms of spikes "shows"

Panel 3 is the tensor the hidden layer receives, one column per timestep. Panel 4 adds it up over time: it's a
noisy copy of panel 2, and the noise is what the network has to see through in a single sample.

Run:

    uv run python -m burstlab.experiments.encoder_demo                    # writes runs/encoder_demo.png
    uv run python -m burstlab.experiments.encoder_demo --normalization none
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import torch

from burstlab.data import mnist_loaders
from burstlab.encoders import EncoderParameters, pixels_to_rates, poisson_spikes

DT = 1e-3  # §3.9: 1 ms timestep
N_STEPS = 100  # §3.8: each sample lasts 100 ms


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--normalization", default=EncoderParameters().normalization)
    parser.add_argument("--n-digits", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path("runs/encoder_demo.png"))
    args = parser.parse_args()

    p = EncoderParameters(normalization=args.normalization)
    train_loader, _ = mnist_loaders(batch_size=args.n_digits, seed=args.seed)
    images, labels = next(iter(train_loader))  # (n_digits, 784), (n_digits,)

    rates = pixels_to_rates(images, p)  # (n_digits, 784) Hz
    gen = torch.Generator().manual_seed(args.seed)
    spikes = poisson_spikes(rates, N_STEPS, DT, gen)  # (100, n_digits, 784)
    counts = spikes.sum(dim=0)  # (n_digits, 784) spikes per pixel over the sample

    print(f"encoder parameters: {p._asdict()}")
    print(f"images {tuple(images.shape)}  rates {tuple(rates.shape)}  spikes {tuple(spikes.shape)}")
    for k in range(args.n_digits):
        print(
            f"  digit {labels[k].item()}: mean intensity {images[k].mean():.3f}, "
            f"mean rate {rates[k].mean():.1f} Hz, {int(counts[k].sum())} spikes in {N_STEPS} ms "
            f"({counts[k].sum() / 784:.1f} per pixel)"
        )

    fig, axes = plt.subplots(
        args.n_digits, 4, figsize=(13, 2.6 * args.n_digits), width_ratios=[1, 1.15, 2.4, 1.15]
    )
    fig.suptitle(f"MNIST input encoding, normalization = {p.normalization!r}")
    for k in range(args.n_digits):
        ax = axes[k, 0]
        ax.imshow(images[k].view(28, 28), cmap="gray", vmin=0, vmax=1)
        ax.set_ylabel(f"digit {labels[k].item()}")

        ax = axes[k, 1]
        im = ax.imshow(rates[k].view(28, 28), cmap="viridis", vmin=p.rate_min, vmax=p.rate_max)
        fig.colorbar(im, ax=ax, fraction=0.046, label="Hz")

        ax = axes[k, 2]
        t, pixel = spikes[:, k].nonzero(as_tuple=True)  # one dot per spike
        ax.scatter(t, pixel, s=0.6, color="k", linewidths=0)
        ax.set_xlim(0, N_STEPS)
        ax.set_ylim(784, 0)  # pixel 0 (top-left of the image) at the top
        ax.set_ylabel("input unit (pixel index)")
        if k == args.n_digits - 1:
            ax.set_xlabel("time (ms)")

        ax = axes[k, 3]
        im = ax.imshow(
            counts[k].view(28, 28), cmap="viridis", vmin=0, vmax=p.rate_max * N_STEPS * DT
        )
        fig.colorbar(im, ax=ax, fraction=0.046, label="spikes")

        for col in (0, 1, 3):
            axes[k, col].set_xticks([])
            axes[k, col].set_yticks([])
    titles = [
        "image",
        "rate per pixel",
        f"spikes over one {N_STEPS} ms sample",
        "spike count per pixel",
    ]
    for ax, title in zip(axes[0], titles):
        ax.set_title(title, fontsize=10)

    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=120)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
