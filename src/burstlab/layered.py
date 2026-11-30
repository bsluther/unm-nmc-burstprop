"""Layered network: any number of hidden layers (Stuck et al. 2025, §3.2; Fig. 3A).

AI DISCLOSURE: this file was written by Claude Opus, from a design discussion with Brian Luther. The network
loop is infrastructure (architecture §5). It calls the student-written pieces (burst_cell.py, soma.py, ...).

    input  --W[0]-->  hidden 1  --W[1]-->  hidden 2  ...  --W[-1]-->  output

This generalizes reference.py, which is the same network with exactly one hidden layer and every line written
out. Read reference.py first: this file is that loop with "the hidden layer" replaced by "each hidden layer".
With one hidden layer and the same seed, the two give identical results, bit for bit, and a test holds them to
that (tests/burstlab/test_layered.py). So reference.py stays the readable definition, and this is what the
depth and width experiments of Fig. 3A run.

What depth adds, per timestep (§3.9):
  - Events travel up: each layer's soma gets the events of the layer below, from this step.
  - Bursts travel down: each hidden layer's dendrite gets the bursts of the layer above, from the previous
    step, through the transpose of the forward weights between them (symmetric feedback, §3.7).
  - Every hidden layer has its own regulariser. Only the output layer has the teaching signal.
  - Every weight matrix learns from the trace of the layer below it and the bursts of the layer above it.
So the error enters at the top and takes one timestep per layer to reach the bottom.
"""

import itertools
from typing import NamedTuple

import torch
from torch import Tensor

from burstlab import plasticity
from burstlab.burst_cell import BurstParameters, BurstState, burst_step_signed, burst_step_unsigned
from burstlab.dendrite import (
    dendritic_input_hidden,
    feedback_input_signed,
    feedback_input_unsigned,
)
from burstlab.reference import (
    DEFAULT_PARAMETERS,
    LearningParameters,
    RunConfig,
    feedback_weights,
    rest_state,
)
from burstlab.soma import somatic_input
from burstlab.teachingSig_hiddenTR import (
    output_target_rates,
    regularisation_signal,
    teaching_signal,
)
from burstlab.traces import trace_step


# --- Network shape and weights ---------------------------------------------------------------------------------
class LayeredNetworkParameters(NamedTuple):
    """Size and starting weight scale of a network with any number of hidden layers (§3.2, §3.7).

    n_in:          input units, one per pixel (784).
    hidden_sizes:  neurons in each hidden layer, bottom to top. (100,) is the paper's headline network,
                   (100, 100, 100, 100) its deepest (Fig. 3A1), and (800,) its widest (Fig. 3A2).
    n_out:         output neurons, one per class (10).
    gain:          scale of the initial weights, as in reference.NetworkParameters.

    Use it as the `network` of a reference.RunConfig in place of reference.NetworkParameters.
    """

    n_in: int = 784
    hidden_sizes: tuple[int, ...] = (100,)
    n_out: int = 10
    gain: float = 0.02


def layer_sizes(p) -> tuple[int, ...]:
    """Every layer's size, input first: (784, 100, 10). Accepts either kind of network parameters."""
    hidden = p.hidden_sizes if hasattr(p, "hidden_sizes") else (p.n_hidden,)
    return (p.n_in, *hidden, p.n_out)


def init_weights(p, generator: torch.Generator | None = None) -> list[Tensor]:
    """Random starting weights, one matrix per connection, bottom to top. weights[k] has shape
    (size of layer k + 1, size of layer k), each entry from Normal(0, gain / sqrt(n_pre)) (§3.7).

    `p` is a LayeredNetworkParameters, or a reference.NetworkParameters (one hidden layer).
    """
    sizes = layer_sizes(p)
    return [
        p.gain / n_pre**0.5 * torch.randn(n_post, n_pre, generator=generator)
        for n_pre, n_post in itertools.pairwise(sizes)
    ]


# --- Forward pass, no learning (reference.run_inference) -------------------------------------------------------
def run_inference(
    spikes: Tensor,  # (n_steps, batch, n_in) input event trains
    weights: list[Tensor],
    p: BurstParameters = DEFAULT_PARAMETERS,
    dt: float = 1e-3,
) -> list[Tensor]:
    """Present one batch with learning off (§3.9.2) and count every neuron's events.

    Returns one (batch, n) tensor of event counts per layer of neurons, bottom to top. The last is the output
    layer's: pass it to reference.predict.
    """
    n_steps, batch, _ = spikes.shape
    states = [rest_state(batch, w.shape[0]) for w in weights]
    counts = [torch.zeros_like(s.v_s) for s in states]
    no_input = [
        torch.zeros_like(s.v_d) for s in states
    ]  # nothing reaches the dendrites at test time
    never_burst = [torch.ones_like(s.v_d) for s in states]  # u = 1: bursts aren't used here

    for t in range(n_steps):
        events = spikes[t]
        for k, w in enumerate(
            weights
        ):  # bottom-up: each layer sees this step's events from the layer below
            i_s = somatic_input(events, w, dt)
            (events, _), states[k] = burst_step_unsigned(
                i_s, no_input[k], never_burst[k], states[k], p, dt
            )
            counts[k] = counts[k] + events
    return counts


# --- The same pass, with learning (reference.run_training) -----------------------------------------------------
class LayerSignals(NamedTuple):
    """What one layer of neurons emitted in one timestep.

    events:        0/1 event train.
    bursts:        the unsigned model's bursts, or the signed model's positive bursts.
    bursts_minus:  the signed model's negative bursts. All zeros in the unsigned model.
    """

    events: Tensor
    bursts: Tensor
    bursts_minus: Tensor


def step_layer(
    signed: bool,
    i_s: Tensor,
    i_d: Tensor,
    u: Tensor,
    state: BurstState,
    p: BurstParameters,
    dt: float,
) -> tuple[LayerSignals, BurstState]:
    """One timestep of one layer, with the model's neuron step."""
    if signed:
        (events, plus, minus), state = burst_step_signed(i_s, i_d, u, state, p, dt)
        return LayerSignals(events, plus, minus), state
    (events, bursts), state = burst_step_unsigned(i_s, i_d, u, state, p, dt)
    return LayerSignals(events, bursts, torch.zeros_like(bursts)), state


def feedback_input(
    signed: bool, above: LayerSignals, b: Tensor, dt: float, learn: LearningParameters
) -> Tensor:
    """Dendritic input from the bursts of the layer above (eq. 8 signed, eq. 7 unsigned)."""
    if signed:
        return feedback_input_signed(above.bursts, above.bursts_minus, b, dt)
    if learn.unsigned_feedback == "bursts":
        return feedback_input_unsigned(above.bursts, b, dt)
    if learn.unsigned_feedback == "bursts_minus_baseline":
        # The thesis code's version: with no error, bursts are a fraction p_baseline of events, so this
        # averages zero and the dendrites below see only the error.
        return feedback_input_unsigned(above.bursts - learn.p_baseline * above.events, b, dt)
    raise ValueError(
        f"unknown unsigned_feedback {learn.unsigned_feedback!r}: "
        "expected 'bursts' or 'bursts_minus_baseline'"
    )


def weight_change(
    signed: bool, pre_trace: Tensor, post: LayerSignals, learn: LearningParameters
) -> Tensor:
    """This step's change to one weight matrix (eq. 13 signed, eq. 14 unsigned)."""
    if signed:
        return plasticity.signed_rule(pre_trace, post.bursts, post.bursts_minus, learn.eta)
    return plasticity.unsigned_rule(
        pre_trace, post.bursts, post.events, learn.eta, learn.p_baseline
    )


def run_training(
    spikes: Tensor,  # (n_steps, batch, n_in) input event trains
    labels: Tensor,  # (batch,) class of each sample
    weights: list[Tensor],
    cfg: RunConfig,
    generator: torch.Generator | None = None,
) -> tuple[list[Tensor], list[Tensor]]:
    """Present one batch with learning on (§3.9.1).

    Returns (new_weights, counts), with counts as in run_inference. `weights` itself is not modified.
    """
    learn, teach, p, dt = cfg.learning, cfg.teaching, cfg.neuron, cfg.dt
    if learn.model not in ("signed", "unsigned"):
        raise ValueError(f"unknown model {learn.model!r}: expected 'signed' or 'unsigned'")
    signed = learn.model == "signed"
    weights = list(weights)
    n_steps, batch, n_in = spikes.shape
    n_layers = len(weights)  # layers of neurons: the hidden layers and the output layer
    top = n_layers - 1  # index of the output layer

    states = [rest_state(batch, w.shape[0]) for w in weights]
    counts = [torch.zeros_like(s.v_s) for s in states]
    input_trace = torch.zeros(batch, n_in)
    # Each layer's signals from the previous step. Nothing has been emitted yet.
    zeros = [torch.zeros_like(s.v_s) for s in states]
    previous = [LayerSignals(z, z, z) for z in zeros]
    target = output_target_rates(labels, weights[top].shape[0], teach.rate_high, teach.rate_low)

    for t in range(n_steps):
        u = [torch.rand(batch, w.shape[0], generator=generator) for w in weights]

        # --- Every layer of neurons, bottom-up ---
        current: list[LayerSignals] = []
        events_below = spikes[t]
        for k in range(n_layers):
            # Soma: this step's events from the layer below (eq. 6).
            i_s = somatic_input(events_below, weights[k], dt)
            if k < top:
                # Hidden dendrite: the PREVIOUS step's bursts from the layer above, through the transposed
                # forward weights (eqs. 7-8), plus this layer's regulariser (eqs. 10, 12).
                # The layer above is another hidden layer unless it is the output layer.
                b = feedback_weights(weights[k + 1], learn, between_hidden=k + 1 < top)
                i_fb = feedback_input(signed, previous[k + 1], b, dt, learn)
                r = regularisation_signal(states[k].trace, teach.rate_hidden, teach.gamma_r)
                i_d = dendritic_input_hidden(i_fb, r)
            else:
                # Output dendrite: the teaching signal (eqs. 9, 11).
                i_d = teaching_signal(states[k].trace, target, teach.gamma_t)
            signals, states[k] = step_layer(signed, i_s, i_d, u[k], states[k], p, dt)
            current.append(signals)
            counts[k] = counts[k] + signals.events
            events_below = signals.events

        # --- Plasticity, every weight matrix (eqs. 13-14) ---
        # After all layers have stepped, so every layer above used the weights as they were at the start of
        # the step. The presynaptic trace is the layer below's, including this step's events.
        input_trace = trace_step(input_trace, spikes[t], dt, p.tau_trace)
        for k in range(n_layers):
            pre_trace = input_trace if k == 0 else states[k - 1].trace
            weights[k] = weights[k] + weight_change(signed, pre_trace, current[k], learn)

        previous = current
    return weights, counts
