"""Run many training configurations side by side, one per CPU core.

AI DISCLOSURE: this script was written by Claude Opus, from a design discussion with Brian Luther.

Each run is experiments/train_mnist.train with a different reference.RunConfig. Our networks are small enough
that one run is fastest on a single core, so the way to use a many-core machine is many runs at once.

You name the settings to vary by their dotted path in RunConfig, with the values to try:

    --vary learning.eta=3e-6,3e-5  --vary network.gain=0.015,0.03

Layer sizes are written with an x: --vary network.hidden_sizes=100,100x100,100x100x100,100x100x100x100 is the
depth axis of Fig. 3A1, and network.hidden_sizes=100,200,400,800 the width axis of Fig. 3A2.

By default each setting is varied on its own around the baseline ("one at a time"): the example above is the
baseline plus 4 runs. With --grid it's every combination: 4 runs. --seeds repeats every configuration (--first-seed 3 --seeds 2 runs seeds 3 and 4, for a second machine).
--base changes the baseline itself, in the same key=value form. --preset picks which named configuration the
baseline starts from (presets.py): "tuned" is ours, "thesis" follows the thesis code.

Output, under runs/sweeps/<name>/:

    <variant>/seed<k>/     one train_mnist run directory each (config.json, metrics.jsonl, final.pt, done)
    summary.csv            one row per run: its settings and its final and best test accuracy

A run whose directory already has a `done` file is skipped, so an interrupted sweep can be restarted with the
same command.

On another machine: clone the repo, `uv sync`, run the same command, then copy runs/sweeps/<name>/ back
(e.g. rsync -a host:path/to/repo/runs/sweeps/<name>/ runs/sweeps/<name>/).

Run:

    uv run python -m burstlab.experiments.sweep --name try --vary learning.eta=3e-6,3e-5 \\
        --base protocol.epochs=2 --base protocol.train_limit=5000
"""

import argparse
import csv
import itertools
import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from burstlab import presets, reference
from burstlab.experiments.train_mnist import train


def parse_value(text: str):
    """'1e-5' -> 1e-05, '100' -> 100, 'none' -> None, anything else stays a string ('unsigned')."""
    if text.lower() == "none":
        return None
    for convert in (int, float):
        try:
            return convert(text)
        except ValueError:
            pass
    return text


def parse_setting(text: str) -> tuple[str, list[str]]:
    """'learning.eta=3e-6,3e-5' -> ('learning.eta', ['3e-6', '3e-5']). The values stay text until typed_values
    knows what kind of setting they are for."""
    name, _, values = text.partition("=")
    if not values:
        raise argparse.ArgumentTypeError(f"expected name=value[,value...], got {text!r}")
    return name.strip(), [v.strip() for v in values.split(",")]


def typed_values(cfg: reference.RunConfig, name: str, texts: list[str]) -> list:
    """Convert the text of each value to match the setting it is for. A setting that holds a name (such as
    encoder.normalization) keeps its values as text, so the name "none" is not mistaken for "no value"."""
    current = cfg
    for part in name.split("."):
        if part not in current._fields:
            raise AttributeError(
                f"{type(current).__name__} has no setting {part!r} (it has {current._fields})"
            )
        current = getattr(current, part)
    if isinstance(current, str):
        return list(texts)
    if isinstance(current, tuple):  # layer sizes: '100x100' -> (100, 100)
        return [tuple(int(n) for n in t.split("x")) for t in texts]
    return [parse_value(t) for t in texts]


def variants(vary: list[tuple[str, list]], grid: bool) -> list[dict]:
    """The settings of every configuration to run, each as {dotted name: value}. Always includes the baseline
    ({}), first, unless --grid replaces it with the full set of combinations."""
    if grid:
        names = [name for name, _ in vary]
        return [
            dict(zip(names, combo)) for combo in itertools.product(*(values for _, values in vary))
        ]
    return [{}] + [{name: value} for name, values in vary for value in values]


def variant_name(settings: dict) -> str:
    """A directory-friendly name: 'learning.eta=3e-05', 'network.hidden_sizes=100x100', or 'baseline'."""

    def text(value) -> str:
        return "x".join(str(n) for n in value) if isinstance(value, tuple) else str(value)

    return ",".join(f"{name}={text(value)}" for name, value in settings.items()) or "baseline"


def run_one(job: tuple[reference.RunConfig, Path]) -> tuple[Path, list[dict], float]:
    """One training run in its own process, on one core."""
    import torch

    torch.set_num_threads(1)
    cfg, run_dir = job
    t0 = time.time()
    rows = train(cfg, run_dir, verbose=False, download=False)
    return run_dir, rows, time.time() - t0


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--name", required=True, help="the sweep's directory under --out-dir")
    parser.add_argument(
        "--vary", type=parse_setting, action="append", default=[], metavar="NAME=V1,V2"
    )
    parser.add_argument(
        "--base", type=parse_setting, action="append", default=[], metavar="NAME=VALUE"
    )
    parser.add_argument(
        "--preset",
        choices=sorted(presets.PRESETS),
        default="tuned",
        help="the baseline (presets.py)",
    )
    parser.add_argument(
        "--grid", action="store_true", help="every combination, not one setting at a time"
    )
    parser.add_argument(
        "--seeds", type=int, default=1, help="random initializations per configuration"
    )
    parser.add_argument(
        "--first-seed",
        type=int,
        default=0,
        help="number of the first seed, to split seeds across machines",
    )
    parser.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    parser.add_argument("--out-dir", type=Path, default=Path("runs/sweeps"))
    args = parser.parse_args()

    base = presets.preset(args.preset)
    for name, texts in args.base:
        base = reference.with_setting(base, name, typed_values(base, name, texts)[0])
    vary = [(name, typed_values(base, name, texts)) for name, texts in args.vary]

    sweep_dir = args.out_dir / args.name
    jobs, labels = [], {}
    for settings in variants(vary, args.grid):
        cfg = base
        for name, value in settings.items():
            cfg = reference.with_setting(cfg, name, value)
        for seed in range(args.first_seed, args.first_seed + args.seeds):
            run_dir = sweep_dir / variant_name(settings) / f"seed{seed}"
            labels[run_dir] = (settings, seed)
            if not (run_dir / "done").exists():
                jobs.append((cfg._replace(seed=seed), run_dir))
    print(
        f"{len(labels)} runs ({len(labels) - len(jobs)} already done), {args.jobs} at a time -> {sweep_dir}"
    )

    if jobs:
        from burstlab.data import mnist_loaders

        mnist_loaders(1)  # download the data once here, not in every worker at the same moment
    t0 = time.time()
    # "spawn" starts each worker as a fresh Python, which is the safe way to combine processes with torch.
    failed = 0
    with ProcessPoolExecutor(args.jobs, mp_context=multiprocessing.get_context("spawn")) as pool:
        futures = {pool.submit(run_one, job): job[1] for job in jobs}
        for n, future in enumerate(as_completed(futures), 1):
            where = f"[{n}/{len(jobs)}, {time.time() - t0:5.0f} s] {futures[future].relative_to(sweep_dir)}"
            try:
                _, rows, seconds = future.result()
            except Exception as error:  # noqa: BLE001  (one bad configuration must not lose the rest)
                failed += 1
                print(f"{where}: FAILED: {type(error).__name__}: {error}", flush=True)
                continue
            print(f"{where}: final {rows[-1]['accuracy']:.2%} ({seconds:.0f} s)", flush=True)

    write_summary(sweep_dir, labels)
    if failed:
        raise SystemExit(f"{failed} of {len(jobs)} runs failed (see FAILED lines above)")


def write_summary(sweep_dir: Path, labels: dict) -> None:
    """Collect every finished run's metrics into summary.csv and print them, best first."""
    import pandas as pd

    table = []
    for run_dir, (settings, seed) in labels.items():
        if not (run_dir / "done").exists():
            continue
        m = pd.read_json(run_dir / "metrics.jsonl", lines=True)
        last = m.iloc[-1]
        table.append({
            "variant": variant_name(settings), "seed": seed, "epochs": int(last["epoch"]),
            "final_accuracy": last["accuracy"], "best_accuracy": m["accuracy"].max(),
            "correct_hz": last["correct_hz"], "wrong_hz": last["wrong_hz"],
            "hidden_hz": last["hidden_hz"], "hidden_silent": last["hidden_silent"],
            "out_silent": last["out_silent"], "seconds": last["seconds"],
        })  # fmt: skip
    if not table:
        return
    table.sort(key=lambda row: -row["final_accuracy"])
    with (sweep_dir / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    print(f"\n{'variant':40s} seed  final   best | correct  wrong Hz | hidden Hz silent | seconds")
    for r in table:
        print(
            f"{r['variant']:40s} {r['seed']:4d} {r['final_accuracy']:6.2%} {r['best_accuracy']:6.2%} | "
            f"{r['correct_hz']:7.1f} {r['wrong_hz']:8.1f} | {r['hidden_hz']:9.1f} {r['hidden_silent']:6.0%} | "
            f"{r['seconds']:7.0f}"
        )
    print(f"saved {sweep_dir / 'summary.csv'}")


if __name__ == "__main__":
    main()
