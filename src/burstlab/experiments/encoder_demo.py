"""What the network's input looks like: MNIST digits turned into spike trains (Stuck et al. 2025, §3.8).

AI DISCLOSURE: this script was written by Claude Opus, from a design discussion with Brian Luther.

For a few digits it shows each stage of the input pipeline, one row per digit:

    1. the image as loaded                        data.mnist_loaders            intensities 0..1
    2. the firing rate of each pixel              encoders.pixels_to_rates      Hz, 20..200
    3. the spikes over one 100 ms sample          encoders.poisson_spikes       0/1, (100 steps, 784 pixels)
    4. the spike count of each pixel, as an image                               what 100 ms of spikes "shows"

Panel 3 is the tensor the hidden layer receives, one column per timestep. Panel 4 adds it up over time: it's a
noisy copy of panel 2, and the noise is what the network has to see through in a single sample.

With `--spikes stack`, panel 3 instead shows a few of the 1 ms timesteps as 28 x 28 frames stacked in depth. The
network gets each frame flattened to 784 values, but the 2D layout makes it visible that a single frame barely
shows the digit, and only the sum over many frames (panel 4) does.

Run:

    uv run python -m burstlab.experiments.encoder_demo                    # writes runs/encoder_demo.png
    uv run python -m burstlab.experiments.encoder_demo --normalization none
    uv run python -m burstlab.experiments.encoder_demo --spikes stack     # writes runs/encoder_demo_stack.png
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import Polygon
from matplotlib.transforms import Affine2D

from burstlab.data import mnist_loaders
from burstlab.encoders import EncoderParameters, pixels_to_rates, poisson_spikes

DT = 1e-3  # §3.9: 1 ms timestep
N_STEPS = 100  # §3.8: each sample lasts 100 ms
SIDE = 28  # MNIST images are 28 x 28


def draw_frame_stack(
    ax,
    frames: torch.Tensor,
    times: list[int],
    vmax: float = 1.0,
    squash: float = 0.75,
    rise: float = 0.2,
    step: float = 16.0,
) -> None:
    """Draw spike frames as a stack of cards receding to the right, the first frame in front.

    frames: (n, SIDE, SIDE) spike counts, one frame per entry of `times` (start of the frame, in ms). Each card
    is the image seen at an angle: its width is squashed by `squash` and its right edge raised by `rise` * SIDE.
    Cards are `step` data units apart, so each later card is partly hidden behind the one before it.
    """
    n = len(times)
    for k in range(n):
        # Earlier cards in front: each card's image covers the outline of the card behind it.
        z = 2 * (n - k)
        card = Affine2D(np.array([[squash, 0.0, k * step], [rise, 1.0, 0.0], [0.0, 0.0, 1.0]]))
        ax.imshow(
            frames[k].flip(0).numpy(),  # row 0 (top of the image) at the top of the card
            cmap="gray_r",
            vmin=0,
            vmax=vmax,
            origin="lower",
            extent=(0, SIDE, 0, SIDE),
            interpolation="nearest",
            transform=card + ax.transData,
            zorder=z,
        )
        corners = card.transform([[0, 0], [SIDE, 0], [SIDE, SIDE], [0, SIDE]])
        ax.add_patch(
            Polygon(corners, closed=True, fill=False, edgecolor="0.3", linewidth=0.8, zorder=z + 1)
        )
        label = f"{times[k]} ms" if k in (0, n - 1) else f"{times[k]}"
        ax.text(k * step + squash * SIDE / 2, -2.5, label, ha="center", va="top", fontsize=7)

    right = (n - 1) * step + squash * SIDE
    ax.annotate(
        "",
        xy=(right, -8.5),
        xytext=(0, -8.5),
        arrowprops={"arrowstyle": "->", "color": "0.3", "lw": 0.8},
    )
    ax.text(right / 2, -9.5, "time", ha="center", va="top", fontsize=8, color="0.3")
    ax.set_xlim(-1, right + 1)
    ax.set_ylim(-13, SIDE * (1 + rise) + 1)
    ax.set_aspect("equal")
    ax.axis("off")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--normalization", default=EncoderParameters().normalization)
    parser.add_argument("--n-digits", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--spikes",
        choices=["raster", "stack"],
        default="raster",
        help="panel 3: a raster of all 784 inputs, or a stack of 28 x 28 frames",
    )
    parser.add_argument(
        "--n-frames", type=int, default=10, help="frames in the stack, evenly spaced in time"
    )
    parser.add_argument(
        "--bin-ms",
        type=int,
        default=1,
        help="each frame sums this many 1 ms timesteps (1 = what the network gets in one step)",
    )
    parser.add_argument("--dpi", type=int, default=120)
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="default: runs/encoder_demo.png, or runs/encoder_demo_stack.png with --spikes stack",
    )
    args = parser.parse_args()
    if args.out is None:
        args.out = Path(
            "runs/encoder_demo_stack.png" if args.spikes == "stack" else "runs/encoder_demo.png"
        )
    frame_times = list(range(0, N_STEPS, N_STEPS // args.n_frames))[: args.n_frames]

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

    stack = args.spikes == "stack"
    fig, axes = plt.subplots(
        args.n_digits,
        4,
        figsize=(16 if stack else 13, 2.6 * args.n_digits),
        width_ratios=[1, 1.15, 3.6 if stack else 2.4, 1.15],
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
        if args.spikes == "stack":
            frames = torch.stack([spikes[t : t + args.bin_ms, k].sum(dim=0) for t in frame_times])
            draw_frame_stack(
                ax, frames.view(-1, SIDE, SIDE), frame_times, vmax=max(1.0, 0.2 * args.bin_ms)
            )
        else:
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
    if args.spikes == "raster":
        spikes_title = f"spikes over one {N_STEPS} ms sample"
    elif args.bin_ms == 1:
        spikes_title = f"spikes in {len(frame_times)} of the {N_STEPS} timesteps (1 ms each)"
    else:
        spikes_title = f"spikes per pixel in {len(frame_times)} windows of {args.bin_ms} ms"
    titles = ["image", "rate per pixel", spikes_title, "spike count per pixel"]
    for ax, title in zip(axes[0], titles):
        ax.set_title(title, fontsize=10)

    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=args.dpi)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
