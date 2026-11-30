"""BPTT baseline: the same spiking network trained with surrogate gradients in Norse (Stuck et al.
2025, §3.10, Fig. 3 A1-A3).

AI DISCLOSURE: this script was written by Claude Opus 5.5, at Dan's request, as the BPTT comparison
for Fig. 3 of Stuck et al. 2025. Summary of the request and the decisions behind it:
  - Dan asked for a BPTT MNIST classifier built in Norse, saved as experiments/baseline.py, that can
    recreate the BPTT curves in Fig. 3 A1 (test error vs depth, 1-4 hidden layers of 100), A2 (test
    error vs width, 100/200/400/800, one hidden layer) and A3 (test accuracy vs epoch, 4x100, 200
    epochs). A1 and A2 are mean +- SEM over 10 seeds; A3's error bars are a standard deviation over
    10 runs (Fig. 3 caption).
  - §3.10 fixes only a few things: a "sigmoid" surrogate gradient, the same neuron dynamics and
    parameters as the somatic compartment (§3.1.2), the same input encoding (§3.8), 100 ms per
    sample, and a learning rate of 2e-4. The loss, optimizer, batch size and surrogate slope are not
    given. The defaults chosen here, and why, are listed under "Choices the paper leaves open"
    below.
  - The Burstprop multilayer code (layered.py, reference.py, the burst/soma/dendrite files) is being
    debugged separately, so this script only imports infrastructure from burstlab (data.py and
    encoders.py) and touches none of the learning code. dt and the sample length are written out
    here (the same values as reference.RunConfig) so that a broken Burstprop file can't stop the
    baseline from running.
  - Infrastructure, so the function bodies are Claude's (burstlab AGENTS.md, "Work split").

What is simulated. Each layer is a population of dimensionless LIF somata (eq. 1-3): tau_s = 10 ms,
threshold 1, reset to 0, no refractory period, forward Euler with dt = 1 ms. This is Norse's LIFBox
neuron exactly (docs/norse/stuck2025-api-map.md, "Soma" row), so its parameters are Norse's
LIFBoxParameters and its reset is Norse's reset function. Layers are fully connected with no bias
(eq. 6). The network is updated bottom-up within each timestep (§3.9). There is no dendrite and no
feedback: BPTT gets its error signal from autograd instead. The prediction is the output neuron with
the most spikes over the 100 ms (§3.9.2), the same rule Burstprop uses.

Choices the paper leaves open (replication notes §6, "BPTT baseline"):
  - Surrogate: a logistic sigmoid, d spike / d v = slope * s * (1 - s) with s = sigmoid(slope * (v -
    v_th)). Norse has no logistic surrogate (its "super" is the fast sigmoid 1 / (alpha |x| + 1)^2,
    gotchas G13), so this file adds one as a custom autograd Function. Everything else in the step
    is Norse's. --surrogate super switches to Norse's own lif_box_feed_forward_step, for comparison.
  - Surrogate slope: 5 per unit of (v - v_th). In 2-epoch smoke runs (784-100-10, lr 2e-4) slope 5
    reached 33% test accuracy against 22% for slope 10, and matched Norse's "super". The paper
    doesn't pin it.
  - Loss: cross-entropy on the output spike counts (counts act as logits). It trains the same
    quantity that the prediction reads out.
  - Optimizer: Adam at the paper's learning rate, 2e-4. Batch size 100, the same as our Burstprop
    runs.
  - Input scaling and initial weights. A presynaptic spike enters as Norse's input current w, so one
    spike moves v by w * dt / tau_s = 0.1 w (gotchas G2). Weights start Normal(0, gain /
    sqrt(n_pre)) (§3.7) with gain 20. This is the same forward network as our Burstprop runs:
    soma.somatic_input divides by dt (option (b)) and uses gain 0.02, and 0.02 / dt = 20. Both start
    with the hidden layer near 49 Hz. The difference is what Adam's fixed step of 2e-4 means. At
    Burstprop's scale (weights near 7e-4) one step is about a third of a weight, and in smoke runs
    the output layer went silent after one epoch and stayed at chance. At Norse's scale (weights
    near 0.7) it is a small step, which matches the paper's 200 epochs. --input-scale per_dt --gain
    0.02 gives the other convention.
  - Encoding: encoders.pixels_to_rates and encoders.poisson_spikes with their defaults
    (mean-normalised images, 20-200 Hz, 100 steps of 1 ms), as in train_mnist.py. Fresh Poisson
    spikes are drawn every epoch.

Every run writes a directory (architecture §11), the same layout as train_mnist.py:

    <out-dir>/runs/<network>/seed<k>/
        config.json     every setting of the run
        metrics.jsonl   one line per epoch (the first is epoch 0, before training): test
                        accuracy and error, training loss and accuracy, firing rates per layer,
                        elapsed time
        final.pt        the weights at the end, bottom to top
        done            written last, so an interrupted run can be told from a finished one

A run whose directory already has `done` and the same settings is skipped, so an interrupted sweep
restarts where it stopped, and A1 and A3 share their 4x100 runs. A run that was interrupted part-way
carries on from its last finished epoch: after every epoch it writes `checkpoint.pt` (weights,
optimizer state, random generators, metrics so far), and the same command picks it up. The result is
the same as an uninterrupted run. The sweep modes then write

    <out-dir>/<mode>.json   per configuration: each seed's final and best test error and its
                            learning curve, and the mean, SEM and standard deviation across seeds
    <out-dir>/<mode>.png    the figure panel, with the BPTT numbers the paper quotes in §4.1
                            marked for reference

Cost and devices. One epoch is 60,000 images x 100 timesteps through autograd. The networks are
small, so the time goes into launching tens of thousands of tiny operations per batch, not into
arithmetic (a 4x100 batch is about 36,000 PyTorch operations). Two ways to go faster:
  - CPU: --jobs N runs N seeds side by side, one core each.
  - GPU: --device auto (the default) uses the GPU when PyTorch sees one, including AMD cards with a
    ROCm build of PyTorch. Sweeps then train all seeds of a network together in one model
    (--stack-seeds, SpikingMLP), so the launches are shared by 10 networks instead of 1. One run on
    its own is not faster on a GPU than on the CPU.
To time your machine, run one epoch and read the seconds column, e.g.
--mode a3 --epochs 1 --seeds 10 --out-dir runs/timing, then multiply by 200.

Run (from the repo root):

    uv run python -m burstlab.experiments.baseline --depth 1 --width 100 --epochs 3 --seed 0

    # a quick look
    uv run python -m burstlab.experiments.baseline --epochs 1 --train-limit 2000 --test-limit 1000

    # Fig. 3 A1, A2, A3 (200 epochs, 10 seeds each, 10 runs at a time)
    uv run python -m burstlab.experiments.baseline --mode a1 --seeds 10 --jobs 10
    uv run python -m burstlab.experiments.baseline --mode a2 --seeds 10 --jobs 10
    uv run python -m burstlab.experiments.baseline --mode a3 --seeds 10 --jobs 10

    # all seven networks of the three panels in one resumable sweep, 3 seeds, then the three panels
    uv run python -m burstlab.experiments.baseline --mode all --seeds 3 --jobs 10 --device cpu

    # replot what has finished, without training
    uv run python -m burstlab.experiments.baseline --mode a1 --plot-only
"""

import argparse
import itertools
import json
import math
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import NamedTuple

import torch
from norse.torch.functional.lif_box import (
    LIFBoxFeedForwardState,
    LIFBoxParameters,
    lif_box_feed_forward_step,
)
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset

from burstlab.data import mnist_loaders
from burstlab.encoders import DEFAULT_ENCODER_PARAMETERS, pixels_to_rates, poisson_spikes

N_IN, N_OUT = 784, 10

# The BPTT numbers the paper states in its text (§4.1). Fig. 3 itself isn't tabulated, so these are
# the only exact values to compare against: test accuracy, %, mean +- SEM over 10 seeds.
PAPER_BPTT_ACCURACY = {(100,): 97.7, (100, 100, 100, 100): 84.0}


# --- Settings -------------------------------------------------------------------------------------
class BaselineConfig(NamedTuple):
    """Every setting of one BPTT run. Saved as config.json (`._asdict()`).

    hidden_sizes:  neurons per hidden layer, bottom to top. (100,) is the paper's 784-100-10.
    epochs:        passes over the training set (paper: 200 for BPTT).
    lr:            Adam learning rate (§3.10: 2e-4).
    batch_size:    images per gradient step (not in the paper).
    surrogate:     "sigmoid" (logistic, this file) or "super" (Norse's fast sigmoid).
    slope:         surrogate width. Logistic slope for "sigmoid", Norse's alpha for "super".
    input_scale:   "norse" (a spike adds w to the input current) or "per_dt" (adds w / dt, as in
                   soma.somatic_input).
    gain:          initial weights ~ Normal(0, gain / sqrt(n_pre)).
    train_limit:   images per epoch, None for all 60,000.
    test_limit:    test images per evaluation, None for all 10,000.
    seed:          seeds the weights, the shuffling and the Poisson spikes.
    dt, n_steps:   timestep (s) and timesteps per sample (§3.8-3.9: 1 ms, 100).
    """

    hidden_sizes: tuple[int, ...] = (100,)
    epochs: int = 200
    lr: float = 2e-4
    batch_size: int = 100
    surrogate: str = "sigmoid"
    slope: float = 5.0
    input_scale: str = "norse"
    gain: float = 20.0
    train_limit: int | None = None
    test_limit: int | None = None
    seed: int = 0
    dt: float = 1e-3
    n_steps: int = 100


def config_dict(cfg: BaselineConfig) -> dict:
    """cfg as plain JSON-ready data, with the encoder settings it uses."""
    d = cfg._asdict()
    d["hidden_sizes"] = list(cfg.hidden_sizes)
    d["encoder"] = DEFAULT_ENCODER_PARAMETERS._asdict()
    d["loss"] = "cross_entropy(output spike counts)"
    d["optimizer"] = "adam"
    return d


def network_name(hidden_sizes: tuple[int, ...]) -> str:
    """(100, 100) -> '100x100'. Used for run directory names and plot labels."""
    return "x".join(str(n) for n in hidden_sizes)


# --- The neuron: Norse's LIFBox soma with a logistic-sigmoid surrogate ----------------------------
class SigmoidSpike(torch.autograd.Function):
    """Forward: the spike, heaviside(x) with x = v - v_th (strict >, like Norse, gotchas G4).
    Backward: the derivative of sigmoid(slope * x), which is what §3.10's "sigmoid function" refers
              to."""

    @staticmethod
    def forward(ctx, x: Tensor, slope: float) -> Tensor:
        ctx.save_for_backward(x)
        ctx.slope = slope
        return (x > 0).to(x.dtype)

    @staticmethod
    def backward(ctx, grad_output: Tensor):
        (x,) = ctx.saved_tensors
        s = torch.sigmoid(ctx.slope * x)
        return grad_output * ctx.slope * s * (1 - s), None


def lif_box_step(
    x: Tensor, v: Tensor, p: LIFBoxParameters, dt: float, surrogate: str, slope: float
) -> tuple[Tensor, Tensor]:
    """One Euler step of a layer of somata (eq. 3): returns (spikes, new v).

    With surrogate="super" this is Norse's lif_box_feed_forward_step as it is. With "sigmoid" it is
    the same three lines of that function (integrate, threshold, reset with Norse's reset function)
    with the threshold swapped for SigmoidSpike, because Norse can't select a logistic surrogate
    (G13). check_against_norse() tests that the two give identical spikes and voltages.
    """
    if surrogate == "super":
        z, state = lif_box_feed_forward_step(
            x, LIFBoxFeedForwardState(v=v), p._replace(alpha=torch.tensor(slope)), dt
        )
        return z, state.v
    if surrogate != "sigmoid":
        raise ValueError(f"unknown surrogate {surrogate!r}: expected 'sigmoid' or 'super'")
    v_decayed = v + dt * p.tau_mem_inv * (x + p.v_leak - v)
    z = SigmoidSpike.apply(v_decayed - p.v_th, slope)
    return z, p.reset_method(z, v_decayed, p.v_reset, p.v_th)


def check_against_norse(n: int = 50, steps: int = 200, seed: int = 0) -> None:
    """Our sigmoid step must match Norse's LIFBox step exactly in the forward pass."""
    g = torch.Generator().manual_seed(seed)
    p = LIFBoxParameters()
    v_ours = v_norse = torch.zeros(4, n)
    for _ in range(steps):
        x = 3 * torch.rand(4, n, generator=g)
        z_ours, v_ours = lif_box_step(x, v_ours, p, 1e-3, "sigmoid", 10.0)
        z_norse, state = lif_box_feed_forward_step(x, LIFBoxFeedForwardState(v=v_norse), p, 1e-3)
        v_norse = state.v
        assert torch.equal(z_ours, z_norse) and torch.allclose(v_ours, v_norse)


# --- The network ----------------------------------------------------------------------------------
class SpikingMLP(nn.Module):
    """784 -> hidden_sizes -> 10, every layer LIF somata, fully connected, no bias (eq. 6).

    One module holds n_seeds independent networks side by side, the "seed" axis. Each has its own
    weights, drawn from its own seed, and they never interact: the loss is a sum over seeds, so
    each network's gradient depends only on its own loss, and Adam updates every weight on its own.
    Training seeds together therefore gives the same results as training them one at a time (up to
    float rounding), but runs many networks per GPU kernel launch. On a GPU, kernel launches, not
    arithmetic, are what limit a network this small.

    forward(spikes) takes (n_steps, n_seeds, batch, 784) input event trains and returns one
    (n_seeds, batch, n) spike-count tensor per layer of neurons, bottom to top. The last is the
    output layer's: argmax for the prediction, and the logits of the loss. The whole 100-step
    simulation stays in the autograd graph, which is what BPTT means.
    """

    def __init__(self, cfg: BaselineConfig, generators: list[torch.Generator]):
        super().__init__()
        self.cfg = cfg
        sizes = [N_IN, *cfg.hidden_sizes, N_OUT]
        # weights[k][s] has shape (n_post, n_pre), the layout of nn.Linear.weight. Each seed's
        # generator draws its layers bottom to top: §3.7, the same draw as layered.init_weights.
        self.weights = nn.ParameterList(
            nn.Parameter(
                torch.stack(
                    [
                        cfg.gain / n_pre**0.5 * torch.randn(n_post, n_pre, generator=g)
                        for g in generators
                    ]
                )
            )
            for n_pre, n_post in itertools.pairwise(sizes)
        )
        # Norse's defaults already are the paper's soma: tau_s = 10 ms, v_th = 1, reset to 0
        # (api-map "Soma").
        self.neuron = LIFBoxParameters()
        if cfg.input_scale not in ("per_dt", "norse"):
            raise ValueError(f"unknown input_scale {cfg.input_scale!r}")
        self.input_factor = 1.0 / cfg.dt if cfg.input_scale == "per_dt" else 1.0

    def to(self, *args, **kwargs):
        # Move the neuron parameters too, so no step mixes CPU and GPU tensors (gotchas G14 lists
        # which Norse tuples lack .to(); LIFBoxParameters has it).
        module = super().to(*args, **kwargs)
        module.neuron = module.neuron.to(*args, **kwargs)
        return module

    def forward(self, spikes: Tensor) -> list[Tensor]:
        n_steps, n_seeds, batch, _ = spikes.shape
        cfg = self.cfg
        v = [spikes.new_zeros(n_seeds, batch, w.shape[1]) for w in self.weights]
        counts = [torch.zeros_like(vk) for vk in v]
        weights_t = [w.transpose(1, 2) for w in self.weights]  # (n_seeds, n_pre, n_post)
        for t in range(n_steps):  # §3.9: bottom-up within each timestep
            z = spikes[t]
            for k, w_t in enumerate(weights_t):
                x = torch.bmm(z, w_t)  # eq. 6 for every seed at once
                if self.input_factor != 1.0:
                    x = x * self.input_factor
                z, v[k] = lif_box_step(x, v[k], self.neuron, cfg.dt, cfg.surrogate, cfg.slope)
                counts[k] = counts[k] + z
        return counts


# --- Devices ------------------------------------------------------------------------------------
def resolve_device(name: str) -> str:
    """'auto' -> 'cuda' when PyTorch sees a GPU, else 'cpu'. AMD GPUs show up as 'cuda' too: ROCm
    builds of PyTorch reuse the torch.cuda API (torch.version.hip is set instead of
    torch.version.cuda)."""
    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def describe_device(device: str) -> str:
    if device.startswith("cuda"):
        backend = (
            f"ROCm/HIP {torch.version.hip}" if torch.version.hip else f"CUDA {torch.version.cuda}"
        )
        return f"{device}: {torch.cuda.get_device_name(device)} ({backend})"
    return device


# --- Training and evaluation ----------------------------------------------------------------------
def encode(
    images: Tensor, cfg: BaselineConfig, generators: list[torch.Generator], device: str
) -> Tensor:
    """Images -> (n_steps, n_seeds, batch, 784) Poisson spikes, exactly as the Burstprop runs make
    them (§3.8). images is (n_seeds, batch, 784), or (batch, 784) to show every seed the same
    images. Each seed's spikes come from its own generator, made on `device` so that nothing large
    crosses from CPU to GPU."""
    images = images.to(device)
    if images.dim() == 2:
        images = images.expand(len(generators), *images.shape)
    return torch.stack(
        [
            poisson_spikes(pixels_to_rates(img), cfg.n_steps, cfg.dt, g)
            for img, g in zip(images, generators)
        ],
        dim=1,
    )


def evaluate(
    model: SpikingMLP,
    loader: DataLoader,
    cfg: BaselineConfig,
    generators: list[torch.Generator],
    device: str,
) -> list[dict]:
    """Per seed: test accuracy and mean firing rate per layer (Hz) over a whole loader, no
    gradients. Every seed sees the same test images, with its own Poisson spikes."""
    n_seeds = len(generators)
    correct = torch.zeros(n_seeds)
    rate_sums = None
    n = 0
    seconds = cfg.n_steps * cfg.dt
    with torch.no_grad():
        for images, labels in loader:
            counts = model(encode(images, cfg, generators, device))
            labels = labels.to(device)
            correct += (counts[-1].argmax(dim=2) == labels).sum(dim=1).cpu()
            n += len(labels)
            # (n_layers, n_seeds): summed over the batch, so later division by n gives the mean
            sums = torch.stack([c.mean(dim=2).sum(dim=1) / seconds for c in counts]).cpu()
            rate_sums = sums if rate_sums is None else rate_sums + sums
    return [
        {
            "test_accuracy": correct[s].item() / n,
            "test_error": 1 - correct[s].item() / n,
            # hidden layers bottom to top, then the output layer
            "rates_hz": (rate_sums[:, s] / n).tolist(),
        }
        for s in range(n_seeds)
    ]


def limited(loader: DataLoader, limit: int | None, batch_size: int, shuffle: bool, seed: int):
    """The loader itself, or a fixed first-`limit` subset of its dataset."""
    if limit is None:
        return loader
    subset = Subset(loader.dataset, range(min(limit, len(loader.dataset))))
    order = torch.Generator().manual_seed(seed) if shuffle else None
    return DataLoader(subset, batch_size=batch_size, shuffle=shuffle, generator=order)


def train(
    cfgs: list[BaselineConfig], run_dirs: list[Path], device: str = "cpu", verbose: bool = True
) -> list[list[dict]]:
    """BPTT runs that differ only in seed, trained side by side (SpikingMLP). Writes one run_dir
    per seed (module docstring) and returns each seed's metrics rows, one per epoch.

    Each seed keeps everything a run on its own would have: its own initial weights, its own
    shuffling of the training set, and its own Poisson spikes. On the CPU a seed's results are
    the same whether it is trained alone or with others. A GPU draws different random spikes from
    the same seed than the CPU does, so GPU and CPU runs of one seed differ (statistically alike).
    """
    base = cfgs[0]
    if any(c._replace(seed=base.seed) != base for c in cfgs):
        raise ValueError("runs trained together may differ only in their seed")
    for cfg, run_dir in zip(cfgs, run_dirs):
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "done").unlink(missing_ok=True)
    # A checkpoint from an interrupted run of exactly these settings and seeds (see save_checkpoint).
    checkpoint_path = run_dirs[0] / "checkpoint.pt"
    signature = json.loads(json.dumps([config_dict(c) for c in cfgs]))
    checkpoint = None
    if checkpoint_path.exists():
        saved = torch.load(checkpoint_path, weights_only=False)
        if saved["signature"] == signature:
            checkpoint = saved
    for cfg, run_dir in zip(cfgs, run_dirs):
        (run_dir / "config.json").write_text(json.dumps(config_dict(cfg), indent=2))
        if checkpoint is None:
            (run_dir / "metrics.jsonl").unlink(missing_ok=True)

    torch.manual_seed(base.seed)
    # One generator per seed draws the initial weights. On the CPU the same generator then draws
    # the Poisson spikes; a GPU needs a generator of its own, seeded the same way.
    weight_gens = [torch.Generator().manual_seed(c.seed) for c in cfgs]
    on_cpu = torch.device(device).type == "cpu"
    spike_gens = (
        weight_gens
        if on_cpu
        else [torch.Generator(device=device).manual_seed(c.seed) for c in cfgs]
    )
    train_loaders = []
    for c in cfgs:
        loader, _ = mnist_loaders(c.batch_size, seed=c.seed)
        train_loaders.append(limited(loader, c.train_limit, c.batch_size, True, c.seed))
    _, test_loader = mnist_loaders(1000, seed=base.seed)  # big batches: evaluation only
    test_loader = limited(test_loader, base.test_limit, 1000, False, base.seed)

    model = SpikingMLP(base, weight_gens).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=base.lr)
    all_rows: list[list[dict]] = [[] for _ in cfgs]
    t0 = time.time()
    name = network_name(base.hidden_sizes)

    def log(epoch: int, train_stats: list[dict]) -> None:
        results = evaluate(model, test_loader, base, spike_gens, device)
        for s, (cfg, run_dir) in enumerate(zip(cfgs, run_dirs)):
            row = {"epoch": epoch, **train_stats[s], **results[s]}
            row["seconds"] = round(time.time() - t0, 1)
            all_rows[s].append(row)
            with (run_dir / "metrics.jsonl").open("a") as f:
                f.write(json.dumps(row) + "\n")
            if verbose:
                rates = " ".join(f"{r:5.1f}" for r in row["rates_hz"])
                loss = row.get("train_loss")
                print(
                    f"[{name} seed {cfg.seed}] epoch {epoch:3d} | "
                    f"test accuracy {row['test_accuracy']:6.2%} | "
                    f"train loss {'  -  ' if loss is None else f'{loss:5.3f}'} | "
                    f"rates Hz {rates} | {row['seconds']:6.0f} s",
                    flush=True,
                )

    def save_checkpoint(epoch: int) -> None:
        """Everything needed to carry on from the end of this epoch as if nothing had happened: weights,
        optimizer state, every random generator, and the metrics so far. Written to a temporary file
        first, so an interruption while saving can't leave a broken checkpoint."""
        state = {
            "signature": signature,
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "weight_gens": [g.get_state() for g in weight_gens],
            "spike_gens": [g.get_state() for g in spike_gens],
            "loader_gens": [
                None if getattr(ld, "generator", None) is None else ld.generator.get_state()
                for ld in train_loaders
            ],
            "torch_rng": torch.get_rng_state(),
            "rows": all_rows,
        }
        temporary = checkpoint_path.with_suffix(".tmp")
        torch.save(state, temporary)
        temporary.replace(checkpoint_path)

    first_epoch = 1
    if checkpoint is None:
        log(0, [{} for _ in cfgs])
    else:
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        for g, state in zip(weight_gens, checkpoint["weight_gens"]):
            g.set_state(state)
        for g, state in zip(spike_gens, checkpoint["spike_gens"]):
            g.set_state(state)
        for ld, state in zip(train_loaders, checkpoint["loader_gens"]):
            if state is not None:
                ld.generator.set_state(state)
        torch.set_rng_state(checkpoint["torch_rng"])
        all_rows = checkpoint["rows"]
        for rows, run_dir in zip(
            all_rows, run_dirs
        ):  # the metrics file exactly as of the checkpoint
            (run_dir / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        first_epoch = checkpoint["epoch"] + 1
        t0 = time.time() - all_rows[0][-1]["seconds"]  # keep the seconds column cumulative
        if verbose:
            print(
                f"[{name}] resuming after epoch {checkpoint['epoch']} from {checkpoint_path}",
                flush=True,
            )
    for epoch in range(first_epoch, base.epochs + 1):
        total_loss = torch.zeros(len(cfgs), device=device)
        correct = torch.zeros(len(cfgs), device=device)
        seen = 0
        for batches in zip(*train_loaders):  # one batch per seed, each in its own order
            images = torch.stack([b[0] for b in batches])  # (n_seeds, batch, 784)
            labels = torch.stack([b[1] for b in batches]).to(device)  # (n_seeds, batch)
            counts = model(encode(images, base, spike_gens, device))
            out = counts[-1]  # (n_seeds, batch, 10)
            # Cross-entropy per seed (mean over its batch), summed over seeds: each seed's
            # gradient is exactly what it would be alone.
            per_seed = F.cross_entropy(out.transpose(1, 2), labels, reduction="none").mean(1)
            optimizer.zero_grad()
            per_seed.sum().backward()
            optimizer.step()
            n_batch = labels.shape[1]
            total_loss += per_seed.detach() * n_batch
            correct += (out.argmax(dim=2) == labels).sum(dim=1)
            seen += n_batch
        total_loss, correct = total_loss.cpu(), correct.cpu()
        log(
            epoch,
            [
                {
                    "train_loss": total_loss[s].item() / seen,
                    "train_accuracy": correct[s].item() / seen,
                }
                for s in range(len(cfgs))
            ],
        )
        for s, run_dir in enumerate(run_dirs):
            torch.save(
                {"weights": [w[s].detach().cpu() for w in model.weights]}, run_dir / "final.pt"
            )
        save_checkpoint(epoch)
    for run_dir in run_dirs:
        (run_dir / "done").write_text("")
    checkpoint_path.unlink(missing_ok=True)  # finished: the checkpoint has done its job
    return all_rows


# --- Sweeps (Fig. 3 A1-A3) ------------------------------------------------------------------------
SWEEPS = {
    # mode: (hidden layer configurations, x-axis label, x value of each configuration)
    "a1": ([(100,) * d for d in (1, 2, 3, 4)], "hidden layers (100 neurons each)", len),
    "a2": ([(w,) for w in (100, 200, 400, 800)], "hidden neurons (1 hidden layer)", lambda h: h[0]),
    "a3": ([(100, 100, 100, 100)], "epoch", None),
}
# "all": every network of the three panels, each once (A1 and A2 share the 100-neuron network, and A3's
# network is A1's deepest). It trains them in one go and then writes all three panels.
ALL_NETWORKS = [(100,) * d for d in (1, 2, 3, 4)] + [(w,) for w in (200, 400, 800)]


def run_dir_for(out_dir: Path, cfg: BaselineConfig) -> Path:
    return out_dir / "runs" / network_name(cfg.hidden_sizes) / f"seed{cfg.seed}"


def is_done(run_dir: Path, cfg: BaselineConfig) -> bool:
    """Finished, with exactly these settings."""
    if not (run_dir / "done").exists():
        return False
    saved = json.loads((run_dir / "config.json").read_text())
    return saved == json.loads(json.dumps(config_dict(cfg)))


def run_job(job: tuple[list[BaselineConfig], list[Path], str, bool]) -> list[Path]:
    """One group of seeds, trained together (train). With --jobs > 1 on the CPU each group runs in
    its own worker process on one core: these networks are too small for one run to use many cores
    well, so several runs side by side finish sooner."""
    cfgs, run_dirs, device, single_thread = job
    if single_thread:
        torch.set_num_threads(1)
    train(cfgs, run_dirs, device)
    return run_dirs


def read_metrics(run_dir: Path) -> list[dict]:
    with (run_dir / "metrics.jsonl").open() as f:
        return [json.loads(line) for line in f]


def summarize(errors: list[float]) -> dict:
    """mean, SEM and standard deviation of a list of numbers."""
    n = len(errors)
    mean = sum(errors) / n
    std = math.sqrt(sum((e - mean) ** 2 for e in errors) / (n - 1)) if n > 1 else 0.0
    return {"n": n, "mean": mean, "std": std, "sem": std / math.sqrt(n)}


def collect(mode: str, base: BaselineConfig, seeds: list[int], out_dir: Path) -> dict:
    """Gather the finished runs of a sweep into one JSON-ready dict (module docstring,
    <mode>.json)."""
    configs, _, _ = SWEEPS[mode]
    result = {"mode": mode, "settings": config_dict(base), "networks": []}
    for hidden in configs:
        per_seed = []
        for seed in seeds:
            cfg = base._replace(hidden_sizes=hidden, seed=seed)
            run_dir = run_dir_for(out_dir, cfg)
            if not is_done(run_dir, cfg):
                continue
            rows = read_metrics(run_dir)
            per_seed.append(
                {
                    "seed": seed,
                    "final_error": rows[-1]["test_error"],
                    "best_error": min(r["test_error"] for r in rows[1:]),
                    "test_accuracy_by_epoch": [r["test_accuracy"] for r in rows],
                }
            )
        entry = {"hidden_sizes": list(hidden), "runs": per_seed}
        if per_seed:
            entry["final_error"] = summarize([r["final_error"] for r in per_seed])
            entry["best_error"] = summarize([r["best_error"] for r in per_seed])
        result["networks"].append(entry)
    return result


def plot(result: dict, metric: str, out: Path) -> None:
    """Draw one Fig. 3 panel: A1/A2 test error (%) mean +- SEM, A3 test accuracy (%) mean +- std."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    blue, orange, ink = "#257de0", "#f47230", "#444444"
    mode = result["mode"]
    _, xlabel, x_of = SWEEPS[mode]
    fig, ax = plt.subplots(figsize=(5, 3.6))
    nets = [n for n in result["networks"] if n["runs"]]
    if not nets:
        print(f"no finished runs for {mode}, nothing to plot")
        plt.close(fig)
        return

    if mode == "a3":
        net = nets[0]
        curves = torch.tensor([r["test_accuracy_by_epoch"] for r in net["runs"]]) * 100
        epochs = torch.arange(curves.shape[1])
        mean = curves.mean(0)
        std = curves.std(0) if len(curves) > 1 else torch.zeros_like(mean)
        ax.fill_between(epochs, mean - std, mean + std, color=blue, alpha=0.2, linewidth=0)
        ax.plot(epochs, mean, color=blue, linewidth=2, label=f"BPTT (ours, n={len(curves)})")
        paper = PAPER_BPTT_ACCURACY.get(tuple(net["hidden_sizes"]))
        if paper is not None:
            ax.plot([200], [paper], "D", color=orange, markersize=8, label="BPTT (paper, §4.1)")
        ax.set_ylabel("test accuracy (%)")
        ax.set_title(f"Fig. 3 A3: {network_name(tuple(net['hidden_sizes']))}, BPTT", fontsize=10)
    else:
        xs = [x_of(tuple(n["hidden_sizes"])) for n in nets]
        means = [n[metric]["mean"] * 100 for n in nets]
        sems = [n[metric]["sem"] * 100 for n in nets]
        n_seeds = min(n[metric]["n"] for n in nets)
        ax.errorbar(
            xs,
            means,
            yerr=sems,
            color=blue,
            linewidth=2,
            marker="o",
            markersize=8,
            capsize=4,
            label=f"BPTT (ours, n>={n_seeds})",
        )
        paper = [
            (x_of(h), 100 - acc)
            for h, acc in PAPER_BPTT_ACCURACY.items()
            if list(h) in [n["hidden_sizes"] for n in result["networks"]]
        ]
        if paper:
            ax.plot(
                *zip(*paper),
                "D",
                color=orange,
                markersize=8,
                linestyle="none",
                label="BPTT (paper, §4.1)",
            )
        if mode == "a2":
            ax.set_xscale("log", base=2)
        ax.set_xticks(xs, [str(x) for x in xs])
        ax.set_ylabel(f"test error (%), {metric.replace('_', ' ')}")
        ax.set_title(f"Fig. 3 {mode.upper()}: BPTT, mean ± SEM", fontsize=10)

    ax.set_xlabel(xlabel)
    ax.grid(True, color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=ink)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"saved {out}")


def sweep(mode: str, base: BaselineConfig, args: argparse.Namespace) -> None:
    """Train every missing run of a Fig. 3 panel, then write <mode>.json and <mode>.png."""
    configs = ALL_NETWORKS if mode == "all" else SWEEPS[mode][0]
    seeds = list(range(args.seed, args.seed + args.seeds))
    out_dir = args.out_dir
    # Missing runs, grouped so that up to --stack-seeds seeds of one network train together.
    jobs, n_missing = [], 0
    for hidden in configs:
        missing = []
        for seed in seeds:
            cfg = base._replace(hidden_sizes=hidden, seed=seed)
            run_dir = run_dir_for(out_dir, cfg)
            if not is_done(run_dir, cfg):
                missing.append((cfg, run_dir))
        n_missing += len(missing)
        for i in range(0, len(missing), args.stack_seeds):
            group = missing[i : i + args.stack_seeds]
            jobs.append(([c for c, _ in group], [r for _, r in group], args.device, args.jobs > 1))
    print(
        f"{mode}: {len(configs) * len(seeds)} runs, {n_missing} still to train, in {len(jobs)} "
        f"group(s) of up to {args.stack_seeds} seeds on {describe_device(args.device)}"
    )

    # Lowest seed first, and within a seed the largest network first: a complete set of networks for
    # one seed finishes before the next seed's, and the slow runs don't all queue up at the end.
    def weights_in(cfg: BaselineConfig) -> int:
        sizes = (784, *cfg.hidden_sizes, 10)
        return sum(a * b for a, b in itertools.pairwise(sizes))

    jobs.sort(key=lambda job: (job[0][0].seed, -weights_in(job[0][0])))

    if jobs and not args.plot_only:
        mnist_loaders(1)  # download once here, before workers race for it
        if args.jobs > 1:
            # spawn, not fork: the same on Windows, macOS and Linux, and safe with torch threads.
            context = multiprocessing.get_context("spawn")
            with ProcessPoolExecutor(min(args.jobs, len(jobs)), mp_context=context) as pool:
                for future in as_completed([pool.submit(run_job, job) for job in jobs]):
                    for run_dir in future.result():
                        print(f"finished {run_dir}", flush=True)
        else:
            for job in jobs:
                run_job(job)

    if mode == "all":  # everything is trained (or --plot-only): now write each panel
        for panel in ("a1", "a2", "a3"):
            sweep(panel, base, args)
        return
    result = collect(mode, base, seeds, out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{mode}.json").write_text(json.dumps(result, indent=2))
    print(f"saved {out_dir / f'{mode}.json'}")
    for net in result["networks"]:
        if net["runs"]:
            s = net[args.metric]
            print(
                f"  {network_name(tuple(net['hidden_sizes'])):>16}: test error "
                f"{s['mean']:.2%} ± {s['sem']:.2%} (SEM, n={s['n']})"
            )
    plot(result, args.metric, out_dir / f"{mode}.png")


# --- Command line ---------------------------------------------------------------------------------
def main() -> None:
    d = BaselineConfig()
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--mode",
        choices=["single", "a1", "a2", "a3", "all"],
        default="single",
        help="single: one run of --depth x --width (or --hidden). a1/a2/a3: a Fig. 3 panel. "
        "all: the seven networks of the three panels, then all three panels",
    )
    parser.add_argument("--depth", type=int, default=1, help="hidden layers (single mode)")
    parser.add_argument(
        "--width", type=int, default=100, help="neurons per hidden layer (single mode)"
    )
    parser.add_argument(
        "--hidden",
        default=None,
        help="explicit hidden sizes, e.g. 200x100; overrides --depth/--width",
    )
    parser.add_argument("--epochs", type=int, default=d.epochs)
    parser.add_argument(
        "--seed", type=int, default=d.seed, help="seed (single) or first seed (sweeps)"
    )
    parser.add_argument("--seeds", type=int, default=10, help="seeds per configuration (sweeps)")
    parser.add_argument("--lr", type=float, default=d.lr)
    parser.add_argument("--batch-size", type=int, default=d.batch_size)
    parser.add_argument("--surrogate", choices=["sigmoid", "super"], default=d.surrogate)
    parser.add_argument("--slope", type=float, default=d.slope)
    parser.add_argument("--input-scale", choices=["per_dt", "norse"], default=d.input_scale)
    parser.add_argument("--gain", type=float, default=d.gain)
    parser.add_argument(
        "--train-limit", type=int, default=None, help="images per epoch (default all)"
    )
    parser.add_argument("--test-limit", type=int, default=None, help="test images (default all)")
    parser.add_argument(
        "--metric",
        choices=["final_error", "best_error"],
        default="final_error",
        help="what A1/A2 plot: error after the last epoch, or the lowest over training",
    )
    parser.add_argument("--jobs", type=int, default=1, help="runs in parallel (sweeps)")
    parser.add_argument(
        "--device",
        default="auto",
        help="auto (the GPU if PyTorch sees one, else the CPU), cpu, cuda or cuda:N. AMD GPUs "
        "with a ROCm build of PyTorch are 'cuda' too",
    )
    parser.add_argument(
        "--stack-seeds",
        type=int,
        default=None,
        help="sweeps: seeds of one network trained together in one process (SpikingMLP). "
        "Default: all of them on a GPU, 1 on the CPU",
    )
    parser.add_argument(
        "--plot-only", action="store_true", help="sweeps: don't train, just collect"
    )
    parser.add_argument("--out-dir", type=Path, default=Path("runs/baseline"))
    args = parser.parse_args()

    check_against_norse()
    args.device = resolve_device(args.device)
    if args.stack_seeds is None:
        args.stack_seeds = 1 if args.device == "cpu" else args.seeds
    if args.device != "cpu" and args.jobs > 1:
        print(
            "note: --jobs > 1 on a GPU runs several processes on one card; --stack-seeds is "
            "usually the better way to fill it"
        )
    base = d._replace(
        epochs=args.epochs,
        lr=args.lr,
        batch_size=args.batch_size,
        surrogate=args.surrogate,
        slope=args.slope,
        input_scale=args.input_scale,
        gain=args.gain,
        train_limit=args.train_limit,
        test_limit=args.test_limit,
        seed=args.seed,
    )
    if args.mode != "single":
        sweep(args.mode, base, args)
        return

    hidden = (
        tuple(int(n) for n in args.hidden.split("x")) if args.hidden else (args.width,) * args.depth
    )
    cfg = base._replace(hidden_sizes=hidden)
    stamp = datetime.now().astimezone().strftime("%Y%m%d-%H%M%S")
    run_dir = args.out_dir / "single" / f"{network_name(hidden)}-{stamp}"
    print(f"run directory: {run_dir}")
    print(json.dumps(config_dict(cfg)))
    print(f"device: {describe_device(args.device)}")
    train([cfg], [run_dir], args.device)
    print(f"saved {run_dir}")


if __name__ == "__main__":
    main()
