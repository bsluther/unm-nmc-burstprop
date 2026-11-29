"""Train the reference network on MNIST and measure test accuracy (Stuck et al. 2025, §3.9, §4.1).

AI DISCLOSURE: this script was written by Claude Opus, from a design discussion with Brian Luther.

The paper's headline experiment: 784-100-10, symmetric feedback. Its numbers after 100 epochs are 97.2% (signed)
and 96.8% (unsigned) test accuracy.

Each epoch presents all 60,000 training images once with learning on (reference.run_training), then all 10,000
test images with learning off (reference.run_inference). Every run writes a directory (architecture §11):

    runs/train_mnist/<timestamp>/
        config.json     every setting of the run (reference.RunConfig, plus the batch size and epochs)
        metrics.jsonl   one line per evaluation: test accuracy, firing rates, silent fractions, elapsed time
        final.pt        the weights at the end: {"w_hidden": ..., "w_out": ...}

Read the metrics with pandas.read_json(path, lines=True).

Differences from the paper's protocol, on purpose (architecture §4): images are presented in batches, and the
weight changes of the samples in a batch are averaged. The paper presents one image at a time.

Run:

    uv run python -m burstlab.experiments.train_mnist --epochs 3
    uv run python -m burstlab.experiments.train_mnist --epochs 1 --train-limit 5000      # a quick look
"""

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from burstlab import reference
from burstlab.data import mnist_loaders
from burstlab.encoders import pixels_to_rates, poisson_spikes
from burstlab.experiments.memorize import evaluate


def evaluate_loader(
    weights: reference.Weights,
    loader: DataLoader,
    cfg: reference.RunConfig,
    generator: torch.Generator,
    limit: int | None = None,
) -> dict[str, float]:
    """memorize.evaluate over a whole dataset (or its first `limit` images), averaged over the images."""
    totals: dict[str, float] = {}
    n_seen = 0
    for images, labels in loader:
        metrics = evaluate(weights, images, labels, cfg, generator)
        for name, value in metrics.items():
            totals[name] = totals.get(name, 0.0) + value * len(images)
        n_seen += len(images)
        if limit is not None and n_seen >= limit:
            break
    return {name: total / n_seen for name, total in totals.items()}


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--model", choices=["signed", "unsigned"], default="signed")
    parser.add_argument(
        "--eta", type=float, default=1e-6, help="see experiments/memorize.py for this value"
    )
    parser.add_argument("--gain", type=float, default=reference.NetworkParameters().gain)
    parser.add_argument("--batch-size", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument(
        "--train-limit", type=int, default=None, help="images per epoch (default: all)"
    )
    parser.add_argument(
        "--eval-every", type=int, default=10_000, help="images between quick evaluations"
    )
    parser.add_argument("--quick-eval-images", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-dir", type=Path, default=Path("runs/train_mnist"))
    args = parser.parse_args()

    cfg = reference.RunConfig(
        network=reference.NetworkParameters(gain=args.gain),
        learning=reference.LearningParameters(model=args.model, eta=args.eta),
        seed=args.seed,
    )
    run_dir = args.out_dir / datetime.now().astimezone().strftime("%Y%m%d-%H%M%S")
    run_dir.mkdir(parents=True)
    protocol = {
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "train_limit": args.train_limit,
    }
    config = {**reference.config_dict(cfg), "protocol": protocol}
    (run_dir / "config.json").write_text(json.dumps(config, indent=2))
    print(f"run directory: {run_dir}")
    print(json.dumps(config))

    gen = torch.Generator().manual_seed(cfg.seed)
    train_loader, _ = mnist_loaders(batch_size=args.batch_size, seed=cfg.seed)
    _, eval_loader = mnist_loaders(batch_size=1000, seed=cfg.seed)  # big batches: evaluation only
    weights = reference.init_weights(cfg.network, gen)
    t0 = time.time()

    def log(epoch: float, images_seen: int, kind: str, limit: int | None) -> None:
        metrics = evaluate_loader(weights, eval_loader, cfg, gen, limit)
        row = {"epoch": round(epoch, 3), "images_seen": images_seen, "eval": kind,
               "seconds": round(time.time() - t0, 1), **metrics}  # fmt: skip
        with (run_dir / "metrics.jsonl").open("a") as f:
            f.write(json.dumps(row) + "\n")
        print(
            f"epoch {epoch:5.2f} | {kind:5s} test accuracy {metrics['accuracy']:6.2%} | "
            f"correct {metrics['correct_hz']:6.1f} Hz  wrong {metrics['wrong_hz']:5.1f} Hz | "
            f"hidden {metrics['hidden_hz']:5.1f} Hz, {metrics['hidden_silent']:4.0%} silent | "
            f"{time.time() - t0:5.0f} s",
            flush=True,
        )

    log(0.0, 0, "full", None)
    images_seen = 0
    per_epoch = args.train_limit or len(train_loader.dataset)
    for epoch in range(args.epochs):
        seen_this_epoch = 0
        next_quick_eval = args.eval_every
        for images, labels in train_loader:
            spikes = poisson_spikes(pixels_to_rates(images, cfg.encoder), cfg.n_steps, cfg.dt, gen)
            weights, _, _ = reference.run_training(spikes, labels, weights, cfg, gen)
            seen_this_epoch += len(images)
            images_seen += len(images)
            if seen_this_epoch >= per_epoch:
                break
            if seen_this_epoch >= next_quick_eval:
                log(
                    epoch + seen_this_epoch / per_epoch,
                    images_seen,
                    "quick",
                    args.quick_eval_images,
                )
                next_quick_eval += args.eval_every
        log(epoch + 1.0, images_seen, "full", None)
        torch.save({"w_hidden": weights.w_hidden, "w_out": weights.w_out}, run_dir / "final.pt")
    print(f"saved {run_dir}")


if __name__ == "__main__":
    main()
