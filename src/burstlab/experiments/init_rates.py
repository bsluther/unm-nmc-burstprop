"""How strongly does the untrained network fire? A check on the initial weight scale (Stuck et al. 2025, §3.7).

AI DISCLOSURE: this script was written by Claude Opus, from a design discussion with Brian Luther.

The paper doesn't give the scale of the initial weights, so we choose the `gain` in reference.NetworkParameters
by looking at what it does: present MNIST test digits to untrained networks and measure the firing rates.
A good gain puts them near the paper's targets (20 Hz for hidden neurons, 20-200 Hz for outputs, §3.4) with
few neurons silent, because a neuron that never fires can't burst and so can't learn.

Accuracy is printed as a sanity check. An untrained network should be near 10%, a little under when many
outputs are silent (ties go to class 0).

Run:

    uv run python -m burstlab.experiments.init_rates                       # the default gains
    uv run python -m burstlab.experiments.init_rates --gains 0.015 0.02 0.025 --normalization none
"""

import argparse
import json

import torch

from burstlab import reference
from burstlab.data import mnist_loaders
from burstlab.encoders import EncoderParameters, pixels_to_rates, poisson_spikes


def measure(
    cfg: reference.RunConfig, images: torch.Tensor, labels: torch.Tensor
) -> dict[str, float]:
    """Firing-rate statistics of one untrained network on one batch of images."""
    gen = torch.Generator().manual_seed(cfg.seed)
    weights = reference.init_weights(cfg.network, gen)
    spikes = poisson_spikes(pixels_to_rates(images, cfg.encoder), cfg.n_steps, cfg.dt, gen)
    hidden_counts, out_counts = reference.run_inference(spikes, weights, cfg.neuron, cfg.dt)
    duration = cfg.n_steps * cfg.dt  # seconds
    return {
        "hidden_hz": (hidden_counts / duration).mean().item(),
        "hidden_silent": (hidden_counts == 0)
        .float()
        .mean()
        .item(),  # fraction of (sample, neuron) pairs
        "out_hz": (out_counts / duration).mean().item(),
        "out_silent": (out_counts == 0).float().mean().item(),
        "accuracy": (reference.predict(out_counts) == labels).float().mean().item(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--gains", type=float, nargs="+", default=[0.005, 0.01, 0.02, 0.03, 0.05, 0.1]
    )
    parser.add_argument("--normalization", default=EncoderParameters().normalization)
    parser.add_argument("--n-images", type=int, default=512)
    parser.add_argument(
        "--seeds", type=int, default=3, help="random initializations to average over"
    )
    args = parser.parse_args()

    base = reference.RunConfig(encoder=EncoderParameters(normalization=args.normalization))
    print("config (network.gain and seed vary below):")
    print(json.dumps(reference.config_dict(base), indent=2))

    _, test_loader = mnist_loaders(batch_size=args.n_images)
    images, labels = next(iter(test_loader))
    print(f"\n{args.n_images} test images, mean of {args.seeds} initializations")
    print("  gain | hidden: rate   silent | output: rate   silent | accuracy")
    for gain in args.gains:
        runs = [
            measure(
                base._replace(network=base.network._replace(gain=gain), seed=seed), images, labels
            )
            for seed in range(args.seeds)
        ]
        m = {k: sum(r[k] for r in runs) / len(runs) for k in runs[0]}
        print(
            f"{gain:6g} | {m['hidden_hz']:10.1f} Hz {m['hidden_silent']:6.0%} | "
            f"{m['out_hz']:10.1f} Hz {m['out_silent']:6.0%} | {m['accuracy']:7.1%}"
        )


if __name__ == "__main__":
    main()
