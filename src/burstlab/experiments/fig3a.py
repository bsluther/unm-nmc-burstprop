"""Stuck et al. 2025, Fig. 3A from our runs: test error against depth (A1) and width (A2), and learning curves
for the deepest network (A3).

AI DISCLOSURE: this script was written by Claude Opus, from a design discussion with Brian Luther.

It reads run directories written by experiments/sweep.py (or train_mnist.py). Every finished run found under
the directories you name is used, and grouped by what its own config.json says: the model (signed / unsigned)
and the hidden layer sizes. So it doesn't matter how the runs were split across sweeps or machines.

    A1  test error against the number of hidden layers, 100 neurons each (1 to 4)
    A2  test error against the width of a single hidden layer (100 to 800)
    A3  test error per epoch for the network with 4 hidden layers of 100

Test error is 100% minus test accuracy on the 10,000 MNIST test images. Points in A1 and A2 are the mean over
seeds of each run's error after its last epoch, with the standard error of the mean as the bar (the paper's
choice of bar). The summary table also gives the mean of each run's lowest error over training, which is a
little flattering because it picks the epoch using the test set. A3 shows the mean over seeds with a band of
one standard deviation.

The paper's values are drawn only where its text states them (§4.1): one and four hidden layers of 100. Its
other points exist only as marks in the figure. The paper's third algorithm, backpropagation through time, is
shown from the paper only: we have not run it.

Run:

    uv run python -m burstlab.experiments.fig3a runs/sweeps/fig3_signed_depth2 runs/sweeps/fig3_signed_width \\
        runs/sweeps/fig3_unsigned --depth fig3_signed_depth2 fig3_unsigned --width fig3_signed_width fig3_unsigned
    # writes runs/fig3a.png and runs/fig3a_summary.csv

--depth and --width say which directories feed which panel. They are needed because our signed model uses one
setting for the depth panel and another for the width panel (replication notes §10), and both include the
network with one hidden layer of 100.
"""

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

# Test accuracy (%) stated in the paper's text, §4.1: {algorithm: {hidden layers of 100: accuracy}}.
PAPER = {
    "signed": {1: 97.2, 4: 95.9},
    "unsigned": {1: 96.8, 4: 64.0},
    "BPTT": {1: 97.7, 4: 84.0},
}
COLORS = {"signed": "C0", "unsigned": "C1", "BPTT": "0.4"}


def load_runs(roots: list[Path]) -> pd.DataFrame:
    """One row per finished run: model, hidden sizes, seed, epochs, and its per-epoch test error (%)."""
    rows = []
    for root in roots:
        for done in sorted(root.rglob("done")):
            run = done.parent
            config = json.loads((run / "config.json").read_text())
            metrics = pd.read_json(run / "metrics.jsonl", lines=True)
            hidden = config["network"].get("hidden_sizes") or [config["network"]["n_hidden"]]
            rows.append({
                "model": config["learning"]["model"],
                "hidden": tuple(hidden),
                "seed": config["seed"],
                "epochs": int(metrics["epoch"].max()),
                "error": (100 * (1 - metrics["accuracy"])).tolist(),  # index = epoch, 0 is untrained
                "run": str(run),
                "sweep": root.name,
            })  # fmt: skip
    return pd.DataFrame(rows)


def summarize(runs: pd.DataFrame) -> pd.DataFrame:
    """Mean and standard error over seeds, for each model and network shape."""
    runs = runs.assign(
        final=runs["error"].map(lambda e: e[-1]), lowest=runs["error"].map(lambda e: min(e[1:]))
    )
    table = runs.groupby(["sweep", "model", "hidden"]).agg(
        seeds=("seed", "count"),
        epochs=("epochs", "min"),
        final_error=("final", "mean"),
        final_sem=("final", "sem"),
        lowest_error=("lowest", "mean"),
        lowest_sem=("lowest", "sem"),
    )
    return table.reset_index()


def panel(
    ax, table: pd.DataFrame, shapes: list[tuple[int, ...]], x_values: list[int], xlabel: str
) -> None:
    """Test error against depth or width, one line per model."""
    for model in ("signed", "unsigned"):
        rows = table[table["model"] == model].set_index("hidden")
        have = [(x, rows.loc[[s]].iloc[0]) for x, s in zip(x_values, shapes) if s in rows.index]
        if not have:
            continue
        xs = [x for x, _ in have]
        means = [r["final_error"] for _, r in have]
        sems = [0.0 if pd.isna(r["final_sem"]) else r["final_sem"] for _, r in have]
        ax.errorbar(
            xs,
            means,
            yerr=sems,
            marker="o",
            capsize=3,
            color=COLORS[model],
            label=f"{model} (ours)",
        )
    ax.set_xlabel(xlabel)
    ax.set_ylabel("test error (%)")
    ax.set_yscale("log")
    ax.set_xticks(x_values, [str(x) for x in x_values])


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "roots", type=Path, nargs="+", help="directories to search for finished runs"
    )
    parser.add_argument("--out", type=Path, default=Path("runs/fig3a.png"))
    parser.add_argument(
        "--depth", nargs="+", default=None, metavar="SWEEP",
        help="names of the directories whose runs go in A1 and A3 (default: all of them)",
    )  # fmt: skip
    parser.add_argument(
        "--width", nargs="+", default=None, metavar="SWEEP",
        help="names of the directories whose runs go in A2 (default: all of them)",
    )  # fmt: skip
    args = parser.parse_args()

    runs = load_runs(args.roots)
    if runs.empty:
        raise SystemExit(f"no finished runs under {[str(r) for r in args.roots]}")
    table = summarize(runs)
    names = sorted(runs["sweep"].unique())
    depth_names, width_names = args.depth or names, args.width or names

    summary_path = args.out.with_name(args.out.stem + "_summary.csv")
    with summary_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["sweep", "model", "hidden", *table.columns[3:]])
        for _, r in table.iterrows():
            hidden = "x".join(map(str, r["hidden"]))
            writer.writerow([r["sweep"], r["model"], hidden, *[r[c] for c in table.columns[3:]]])
    print(
        "sweep              model     hidden            seeds epochs | final error (%)   "
        "lowest error (%) | paper (%)"
    )
    for _, r in table.iterrows():
        depth = len(r["hidden"]) if set(r["hidden"]) == {100} else None
        paper = PAPER[r["model"]].get(depth)
        print(
            f"{r['sweep']:18s} {r['model']:9s} {'x'.join(map(str, r['hidden'])):17s} "
            f"{r['seeds']:5d} {r['epochs']:6d} | "
            f"{r['final_error']:6.2f} ± {r['final_sem']:4.2f}     {r['lowest_error']:6.2f} ± {r['lowest_sem']:4.2f}"
            f"    | {'' if paper is None else f'{100 - paper:5.1f}'}"
        )

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    fig.suptitle(
        "Stuck et al. 2025, Fig. 3A: ours and the paper's stated values (MNIST, symmetric feedback)"
    )

    depths = [1, 2, 3, 4]
    depth_table = table[table["sweep"].isin(depth_names)]
    width_table = table[table["sweep"].isin(width_names)]
    panel(
        axes[0],
        depth_table,
        [(100,) * d for d in depths],
        depths,
        "hidden layers (100 neurons each)",
    )
    for name, values in PAPER.items():  # the paper's text gives depth 1 and depth 4 only
        axes[0].plot(list(values), [100 - v for v in values.values()], marker="x", ls=":", color=COLORS[name],
                     label=f"{name} (paper)")  # fmt: skip
    axes[0].set_title("A1  depth")

    widths = [100, 200, 400, 800]
    panel(axes[1], width_table, [(w,) for w in widths], widths, "neurons in one hidden layer")
    for name, values in PAPER.items():
        axes[1].plot(
            [100], [100 - values[1]], marker="x", ls="", color=COLORS[name], label=f"{name} (paper)"
        )
    axes[1].set_xscale("log")
    axes[1].set_xticks(widths, [str(w) for w in widths])
    axes[1].minorticks_off()
    axes[1].set_title("A2  width")

    ax = axes[2]
    deepest = runs[(runs["hidden"] == (100,) * 4) & runs["sweep"].isin(depth_names)]
    for model in ("signed", "unsigned"):
        curves = pd.DataFrame(deepest[deepest["model"] == model]["error"].tolist())  # rows = seeds
        if curves.empty:
            continue
        curves = curves.dropna(axis=1)  # epochs every seed has reached
        mean, std = curves.mean(), curves.std().fillna(0)
        ax.plot(
            mean.index,
            mean,
            color=COLORS[model],
            label=f"{model} (ours, {len(curves)} seed{'s' if len(curves) > 1 else ''})",
        )
        ax.fill_between(mean.index, mean - std, mean + std, color=COLORS[model], alpha=0.2, lw=0)
    for name, values in PAPER.items():
        ax.axhline(100 - values[4], color=COLORS[name], ls=":", label=f"{name} (paper, final)")
    ax.set_xlabel("epoch")
    ax.set_ylabel("test error (%)")
    ax.set_yscale("log")
    ax.set_title("A3  learning curves, 4 hidden layers of 100")

    for ax in axes:
        # Plain numbers at 1, 2, 5, 10, 20, 50, ... so that a panel spanning less than a decade still has labels.
        ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.grid(True, which="both", alpha=0.25)
        ax.legend(fontsize=8)
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=130)
    print(f"saved {args.out} and {summary_path}")


if __name__ == "__main__":
    main()
