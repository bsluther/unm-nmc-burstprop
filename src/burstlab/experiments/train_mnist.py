"""Train the reference network on MNIST and measure test accuracy (Stuck et al. 2025, §3.9, §4.1).

AI DISCLOSURE: this script was written by Claude Opus, from a design discussion with Brian Luther.

The paper's headline experiment: 784-100-10, symmetric feedback. Its numbers after 100 epochs are 97.2% (signed)
and 96.8% (unsigned) test accuracy.

Each epoch presents the training images once with learning on (reference.run_training), then all 10,000 test
images with learning off (reference.run_inference). Every run writes a directory (architecture §11):

    <run_dir>/
        config.json     every setting of the run (reference.RunConfig)
        metrics.jsonl   one line per epoch: test accuracy, firing rates, silent fractions, elapsed time
        final.pt        the weights at the end: {"w_hidden": ..., "w_out": ...}
        done            written last, so an interrupted run can be told from a finished one

Read the metrics with pandas.read_json(path, lines=True).

Differences from the paper's protocol, on purpose (architecture §4): images are presented in batches, and the
weight changes of the samples in a batch are averaged. The paper presents one image at a time.

To run many configurations side by side, use experiments/sweep.py, which calls train() from here.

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

# The fast setting found in replication notes §5: batch 100 with eta 1e-5 (so 1e-7 per image).
FAST_LEARNING = reference.LearningParameters(eta=1e-5)


def evaluate_loader(
    weights: reference.Weights,
    loader: DataLoader,
    cfg: reference.RunConfig,
    generator: torch.Generator,
) -> dict[str, float]:
    """memorize.evaluate over a whole dataset, averaged over the images."""
    totals: dict[str, float] = {}
    n_seen = 0
    for images, labels in loader:
        metrics = evaluate(weights, images, labels, cfg, generator)
        for name, value in metrics.items():
            totals[name] = totals.get(name, 0.0) + value * len(images)
        n_seen += len(images)
    return {name: total / n_seen for name, total in totals.items()}


def train(
    cfg: reference.RunConfig, run_dir: Path, verbose: bool = True, download: bool = True
) -> list[dict]:
    """One full training run. Writes run_dir (module docstring) and returns the metrics rows, one per epoch
    (the first is epoch 0, before any training)."""
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(reference.config_dict(cfg), indent=2))
    (run_dir / "metrics.jsonl").unlink(missing_ok=True)
    protocol = cfg.protocol

    gen = torch.Generator().manual_seed(cfg.seed)
    train_loader, _ = mnist_loaders(protocol.batch_size, seed=cfg.seed, download=download)
    _, test_loader = mnist_loaders(
        1000, seed=cfg.seed, download=download
    )  # big batches: evaluation only
    weights = reference.init_weights(cfg.network, gen)
    per_epoch = protocol.train_limit or len(train_loader.dataset)
    rows: list[dict] = []
    t0 = time.time()

    def log(epoch: int) -> None:
        metrics = evaluate_loader(weights, test_loader, cfg, gen)
        row = {
            "epoch": epoch,
            "images_seen": epoch * per_epoch,
            "seconds": round(time.time() - t0, 1),
        }
        row.update(metrics)
        rows.append(row)
        with (run_dir / "metrics.jsonl").open("a") as f:
            f.write(json.dumps(row) + "\n")
        if verbose:
            print(
                f"epoch {epoch:3d} | test accuracy {metrics['accuracy']:6.2%} | "
                f"correct {metrics['correct_hz']:6.1f} Hz  wrong {metrics['wrong_hz']:5.1f} Hz | "
                f"hidden {metrics['hidden_hz']:5.1f} Hz, {metrics['hidden_silent']:4.0%} silent | "
                f"{time.time() - t0:5.0f} s",
                flush=True,
            )

    log(0)
    for epoch in range(1, protocol.epochs + 1):
        seen = 0
        for images, labels in train_loader:
            spikes = poisson_spikes(pixels_to_rates(images, cfg.encoder), cfg.n_steps, cfg.dt, gen)
            weights, _, _ = reference.run_training(spikes, labels, weights, cfg, gen)
            seen += len(images)
            if seen >= per_epoch:
                break
        log(epoch)
        torch.save({"w_hidden": weights.w_hidden, "w_out": weights.w_out}, run_dir / "final.pt")
    (run_dir / "done").write_text("")
    return rows


def main() -> None:
    protocol = reference.ProtocolParameters()
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--model", choices=["signed", "unsigned"], default="signed")
    parser.add_argument("--eta", type=float, default=FAST_LEARNING.eta)
    parser.add_argument("--gain", type=float, default=reference.NetworkParameters().gain)
    parser.add_argument("--batch-size", type=int, default=protocol.batch_size)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument(
        "--train-limit", type=int, default=None, help="images per epoch (default: all)"
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-dir", type=Path, default=Path("runs/train_mnist"))
    args = parser.parse_args()

    cfg = reference.RunConfig(
        network=reference.NetworkParameters(gain=args.gain),
        learning=reference.LearningParameters(model=args.model, eta=args.eta),
        protocol=reference.ProtocolParameters(args.batch_size, args.epochs, args.train_limit),
        seed=args.seed,
    )
    run_dir = args.out_dir / datetime.now().astimezone().strftime("%Y%m%d-%H%M%S")
    print(f"run directory: {run_dir}")
    print(json.dumps(reference.config_dict(cfg)))
    train(cfg, run_dir)
    print(f"saved {run_dir}")


if __name__ == "__main__":
    main()
