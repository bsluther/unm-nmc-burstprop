"""Can the reference network memorize a handful of MNIST digits? (Stuck et al. 2025, §3.9.1)

AI DISCLOSURE: this script was written by Claude Opus, from a design discussion with Brian Luther.

The first test of learning. A network that can't fit 100 images it sees over and over won't classify 10,000 it
has never seen, and this takes seconds instead of hours. It trains reference.run_training on a small fixed set
of training images for many epochs, and after each few epochs measures, on those same images and with
learning off (reference.run_inference):

    accuracy     fraction classified correctly. Starts near 10%; memorizing means it approaches 100%.
    correct Hz   mean rate of the output neuron of each image's own class. Target: 200 Hz.
    wrong Hz     mean rate of the other nine output neurons. Target: 20 Hz.
    hidden Hz    mean rate of the hidden neurons. Target: 20 Hz.
    silent       fraction of hidden / output neurons that emit nothing during a sample. A silent neuron can't
                 burst, so it can't learn.

Results so far (100 images, batch size 10, gain 0.02; replication notes §5):
  - signed, eta 1e-6: memorizes. 93% (seed 0) and 99% (seed 1) after 300 epochs, with the correct output near
    its 200 Hz target and the wrong ones near 20 Hz. At eta 1e-8 nothing visible happens in this few
    presentations, and at 1e-5 the hidden layer goes silent.
  - unsigned: does not memorize yet. At eta 1e-6 the whole network goes silent within 100 epochs. At 1e-7 it
    stays near chance.

Run:

    uv run python -m burstlab.experiments.memorize --epochs 300            # signed model, 100 images, ~1 min
    uv run python -m burstlab.experiments.memorize --model unsigned --eta 1e-7 --epochs 300
"""

import argparse
import json
import time

import torch
from torch import Tensor

from burstlab import layered, reference
from burstlab.data import mnist_loaders
from burstlab.encoders import pixels_to_rates, poisson_spikes


def evaluate(
    weights,  # reference.Weights, or a list of weight matrices from layered.init_weights
    images: Tensor,
    labels: Tensor,
    cfg: reference.RunConfig,
    generator: torch.Generator,
) -> dict:
    """Present every image once with learning off, and summarize how the network responds.

    Works for any number of hidden layers. hidden_hz and hidden_silent cover all hidden neurons together;
    layer_hz and layer_silent list every layer of neurons separately, bottom to top, the output layer last.
    """
    spikes = poisson_spikes(pixels_to_rates(images, cfg.encoder), cfg.n_steps, cfg.dt, generator)
    counts = layered.run_inference(spikes, list(weights), cfg.neuron, cfg.dt)
    out_counts = counts[-1]
    hidden_counts = torch.cat(counts[:-1], dim=1)  # (batch, all hidden neurons)
    duration = cfg.n_steps * cfg.dt
    is_correct_class = torch.nn.functional.one_hot(labels, out_counts.shape[1]).bool()
    return {
        "accuracy": (reference.predict(out_counts) == labels).float().mean().item(),
        "correct_hz": (out_counts[is_correct_class] / duration).mean().item(),
        "wrong_hz": (out_counts[~is_correct_class] / duration).mean().item(),
        "hidden_hz": (hidden_counts / duration).mean().item(),
        "hidden_silent": (hidden_counts == 0).float().mean().item(),
        "out_silent": (out_counts == 0).float().mean().item(),
        "layer_hz": [(c / duration).mean().item() for c in counts],
        "layer_silent": [(c == 0).float().mean().item() for c in counts],
    }


def train_epoch(
    weights: reference.Weights,
    images: Tensor,
    labels: Tensor,
    cfg: reference.RunConfig,
    batch_size: int,
    generator: torch.Generator,
) -> reference.Weights:
    """One pass over the images in a fresh random order, with fresh input spikes."""
    order = torch.randperm(len(images), generator=generator)
    for start in range(0, len(images), batch_size):
        idx = order[start : start + batch_size]
        rates = pixels_to_rates(images[idx], cfg.encoder)
        spikes = poisson_spikes(rates, cfg.n_steps, cfg.dt, generator)
        weights, _, _ = reference.run_training(spikes, labels[idx], weights, cfg, generator)
    return weights


def main() -> None:
    defaults = reference.LearningParameters()
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--model", choices=["signed", "unsigned"], default=defaults.model)
    # Larger than LearningParameters' default: this task has few presentations (module docstring).
    parser.add_argument("--eta", type=float, default=1e-6)
    parser.add_argument("--gain", type=float, default=reference.NetworkParameters().gain)
    parser.add_argument(
        "--feedback-scale", type=float, default=None, help="default: the paper's 10/100"
    )
    parser.add_argument("--n-images", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--eval-every", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    cfg = reference.RunConfig(
        network=reference.NetworkParameters(gain=args.gain),
        learning=reference.LearningParameters(
            model=args.model, eta=args.eta, feedback_scale=args.feedback_scale
        ),
        seed=args.seed,
    )
    print(json.dumps(reference.config_dict(cfg)))
    print(f"{args.n_images} images, batch size {args.batch_size}, {args.epochs} epochs")

    gen = torch.Generator().manual_seed(cfg.seed)
    train_loader, _ = mnist_loaders(batch_size=args.n_images, seed=cfg.seed)
    images, labels = next(iter(train_loader))  # one fixed set of images, reused every epoch
    weights = reference.init_weights(cfg.network, gen)

    print("epoch | accuracy | correct Hz  wrong Hz | hidden Hz | silent: hidden  output")
    t0 = time.time()
    for epoch in range(args.epochs + 1):
        if epoch % args.eval_every == 0 or epoch == args.epochs:
            m = evaluate(weights, images, labels, cfg, gen)
            print(
                f"{epoch:5d} | {m['accuracy']:8.1%} | {m['correct_hz']:10.1f} {m['wrong_hz']:9.1f} | "
                f"{m['hidden_hz']:9.1f} | {m['hidden_silent']:14.0%} {m['out_silent']:7.0%}"
            )
        if epoch < args.epochs:
            weights = train_epoch(weights, images, labels, cfg, args.batch_size, gen)
    print(f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
