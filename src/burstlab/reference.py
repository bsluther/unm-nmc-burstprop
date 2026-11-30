"""Reference network: the paper's one-hidden-layer network, written out by hand (Stuck et al. 2025, §3.2).

AI DISCLOSURE: this file was written by Claude Opus, from a design discussion with Brian Luther. The network
loop is infrastructure (architecture §5). It calls the student-written pieces (burst_cell.py, soma.py, ...).

    input (784 pixels)  --w_hidden-->  hidden (100 neurons)  --w_out-->  output (10 neurons)

This is the "hand-written reference loop" of architecture §6: one fixed network with every step spelled out, so
that each line can be read against the paper. A general simulator comes later and has to reproduce it exactly.

Built in stages:
    stage 1  run_inference: the forward pass with no learning. That is also how the paper tests a trained
             network (§3.9.2): no dendritic input, plasticity off.
    stage 2  run_training: the same forward pass, plus the three things that make it Burstprop. Feedback from
             the output's bursts into the hidden dendrites, a teaching signal and a regulariser, and the
             burst-dependent plasticity rule.
"""

from typing import NamedTuple

import torch
from torch import Tensor

from burstlab import plasticity
from burstlab.burst_cell import (
    BurstParameters,
    BurstState,
    burst_step_signed,
    burst_step_unsigned,
)
from burstlab.dendrite import (
    dendritic_input_hidden,
    feedback_input_signed,
    feedback_input_unsigned,
)
from burstlab.encoders import EncoderParameters
from burstlab.soma import somatic_input
from burstlab.teachingSig_hiddenTR import (
    TeachingParameters,
    output_target_rates,
    regularisation_signal,
    teaching_signal,
)
from burstlab.traces import trace_step

DEFAULT_PARAMETERS = BurstParameters()  # the paper's time constants, threshold and resets


# --- Weights ---------------------------------------------------------------------------------------------------
class Weights(NamedTuple):
    """Feedforward weights. Rows are postsynaptic neurons, columns presynaptic (as in nn.Linear.weight).

    w_hidden: (n_hidden, n_in)   input pixels -> hidden somas
    w_out:    (n_out, n_hidden)  hidden events -> output somas
    """

    w_hidden: Tensor
    w_out: Tensor


class NetworkParameters(NamedTuple):
    """Size and starting weight scale of the network (§3.2, §3.7).

    n_in:      input units, one per pixel (784 for MNIST-like datasets).
    n_hidden:  hidden neurons (paper's headline network: 100).
    n_out:     output neurons, one per class (10).
    gain:      scale of the initial weights: each is drawn from Normal(0, gain / sqrt(n_pre)). The paper gives
               no value. 0.02 is ours, chosen so the untrained network fires at rates near the paper's targets
               (experiments/init_rates.py, replication notes §6). Its sensible range depends on the somatic
               input convention: in soma.somatic_input one spike of weight w moves the potential by w / tau_s.
    """

    n_in: int = 784
    n_hidden: int = 100
    n_out: int = 10
    gain: float = 0.02


DEFAULT_NETWORK_PARAMETERS = NetworkParameters()


def init_weights(
    p: NetworkParameters = DEFAULT_NETWORK_PARAMETERS, generator: torch.Generator | None = None
) -> Weights:
    """Random starting weights: each one drawn from Normal(0, gain / sqrt(n_pre)) (§3.7).

    Dividing by sqrt(n_pre), the number of inputs a neuron has, keeps the total input to a neuron about the
    same size whether it has 784 inputs or 100. It's the usual reason for 1/sqrt(n) initialization in deep
    learning. Weights are zero-mean, so about half start negative (§3.2 allows either sign). There are no biases.
    """
    w_hidden = p.gain / p.n_in**0.5 * torch.randn(p.n_hidden, p.n_in, generator=generator)
    w_out = p.gain / p.n_hidden**0.5 * torch.randn(p.n_out, p.n_hidden, generator=generator)
    return Weights(w_hidden, w_out)


class LearningParameters(NamedTuple):
    """How the network learns (§3.3, §3.5, §3.7).

    model:           which Burstprop variant. One name picks the neuron step, the feedback and the plasticity
                     rule together, so they can't be mismatched:
                       "signed"    positive and negative bursts (burst_step_signed, eq. 8, eq. 13)
                       "unsigned"  one kind of burst, compared with a baseline (burst_step_unsigned, eq. 7, eq. 14)
    eta:             learning rate. The paper's 1e-4 is in its own units. In ours (traces in Hz, and one spike of
                     weight w moving the potential by w / tau_s) the matching value is about 1e-4 * tau^2 = 1e-8
                     (replication notes §5). A starting point, not a settled value.
    feedback:        where the feedback weights come from. One of:
                       "symmetric"  the transpose of the forward weights w_out, kept equal as they learn (§3.7).
                     Feedback alignment and its variants would be new names here.
    feedback_scale:  factor on the feedback weights. None means "use feedback_rule".
    feedback_rule:   how the factor is set from the two layers' sizes when feedback_scale is None. One of:
                       "higher_over_lower"  higher-order neurons / lower-order neurons, the paper's wording
                                            (§3.7): 10 / 100 = 0.1 from the output into a hidden layer of 100.
                       "lower_over_higher"  the inverse, what the thesis code does (replication notes §9):
                                            100 / 10 = 10.
                     Both give 1 between layers of equal size.
    feedback_scale_hidden:  factor on the feedback weights between two hidden layers, when it should differ
                     from the one into the top hidden layer. None means "no separate value": those
                     connections follow feedback_scale / feedback_rule like the rest. Only layered.py has
                     such connections. Bursts multiply on the way down a deep network (replication notes
                     §9), and a value below 1 here damps that.
    unsigned_feedback:  what the unsigned model sends down the feedback connections. One of:
                       "bursts"                 the burst train B, as in eq. 7.
                       "bursts_minus_baseline"  B - B_P * S, what the thesis code does (replication notes
                                                §9). With no error it averages zero, where "bursts" leaves a
                                                baseline in the dendrites below (replication notes §2).
                     Only layered.py implements the second.
    p_baseline:      B_P, the burst probability that the unsigned rule treats as "no error" (eq. 14: 0.5).
    """

    model: str = "signed"
    eta: float = 1e-8
    feedback: str = "symmetric"
    feedback_scale: float | None = None
    p_baseline: float = 0.5
    feedback_rule: str = "higher_over_lower"
    feedback_scale_hidden: float | None = None
    unsigned_feedback: str = "bursts"


class ProtocolParameters(NamedTuple):
    """How the training data is presented (§3.9.1).

    batch_size:   images presented together. Their weight changes are averaged (architecture §4), so the
                  learning per image is eta / batch_size: compare learning rates across runs as that ratio.
                  The paper presents one image at a time. 100 is ours, for speed: it learns the same curve as
                  batch 10 at a tenth of eta, about five times faster (replication notes §5).
    epochs:       passes over the training set (paper: 100).
    train_limit:  images per epoch, or None for the whole training set. For quick looks.
    """

    batch_size: int = 100
    epochs: int = 10
    train_limit: int | None = None


# --- Everything that defines a run -----------------------------------------------------------------------------
class RunConfig(NamedTuple):
    """Every setting of one run, grouped by the part of the pipeline it belongs to. Save config_dict(cfg) with
    a run's results, so two runs can be compared setting by setting.

    encoder:  how images become input spikes (encoders.py).
    network:  layer sizes and initial weight scale.
    neuron:   time constants, threshold and resets of the two-compartment neuron (burst_cell.py).
    learning: which model, the learning rate and the feedback weights.
    teaching: target rates and strengths of the teaching signal and the hidden regulariser
              (teachingSig_hiddenTR.py). Its `tau` is not used here: the rate estimate is the neuron's trace,
              with time constant neuron.tau_trace.
    protocol: batch size, epochs and how much of the training set to use.
    dt:       timestep, seconds (§3.9: 1 ms).
    n_steps:  timesteps per sample (§3.8: 100, so each sample lasts 100 ms).
    seed:     seeds the weights and the input spikes.
    """

    encoder: EncoderParameters = EncoderParameters()
    network: NetworkParameters = NetworkParameters()
    neuron: BurstParameters = BurstParameters()
    learning: LearningParameters = LearningParameters()
    teaching: TeachingParameters = TeachingParameters()
    protocol: ProtocolParameters = ProtocolParameters()
    dt: float = 1e-3
    n_steps: int = 100
    seed: int = 0


def with_setting(cfg, name: str, value):
    """A copy of a config with one setting changed, named by its dotted path: with_setting(cfg, "learning.eta",
    1e-5). Raises AttributeError for a name that doesn't exist, so a typo can't silently do nothing."""
    head, _, rest = name.partition(".")
    if head not in cfg._fields:
        raise AttributeError(f"{type(cfg).__name__} has no setting {head!r} (it has {cfg._fields})")
    return cfg._replace(**{head: with_setting(getattr(cfg, head), rest, value) if rest else value})


def config_dict(cfg) -> dict:
    """A config as plain nested dicts, ready for json.dumps. (NamedTuple._asdict alone doesn't convert the
    tuples nested inside it.)"""
    return {
        name: config_dict(value) if hasattr(value, "_asdict") else value
        for name, value in cfg._asdict().items()
    }


# --- Stage 1: forward pass, no learning --------------------------------------------------------------------------
def rest_state(batch: int, n: int) -> BurstState:
    """A layer at rest: both potentials and the trace at zero (§3.9.1: reset for every sample)."""
    zeros = torch.zeros(batch, n)
    return BurstState(v_s=zeros, v_d=zeros, trace=zeros)


def run_inference(
    spikes: Tensor,  # (n_steps, batch, n_in) input event trains, from encoders.poisson_spikes
    weights: Weights,
    p: BurstParameters = DEFAULT_PARAMETERS,
    dt: float = 1e-3,
) -> tuple[Tensor, Tensor]:
    """Present one batch of encoded samples and count the events of every neuron (§3.9.2).

    Returns (hidden_counts, out_counts): the number of events each hidden and output neuron emitted over the
    sample, shaped (batch, n_hidden) and (batch, n_out). Divide by the sample's duration for rates in Hz.

    No dendritic input and no plasticity, as at test time. With nothing arriving at the dendrites, the signed
    and unsigned models emit the same events (the dendrite only labels events as bursts), so this one function
    serves both.
    """
    n_steps, batch, _ = spikes.shape
    hidden = rest_state(batch, weights.w_hidden.shape[0])
    out = rest_state(batch, weights.w_out.shape[0])
    hidden_counts = torch.zeros_like(hidden.v_s)
    out_counts = torch.zeros_like(out.v_s)
    # At test time nothing reaches the dendrites, and the bursts are not used. u = 1 means "never burst".
    no_input_hidden, no_input_out = torch.zeros_like(hidden.v_d), torch.zeros_like(out.v_d)
    never_hidden, never_out = torch.ones_like(hidden.v_d), torch.ones_like(out.v_d)

    for t in range(n_steps):
        # Bottom-up within the step (§3.9): the hidden layer sees this step's input spikes ...
        i_s_hidden = somatic_input(spikes[t], weights.w_hidden, dt)
        (hidden_events, _), hidden = burst_step_unsigned(
            i_s_hidden, no_input_hidden, never_hidden, hidden, p, dt
        )
        # ... and the output layer sees this step's hidden events.
        i_s_out = somatic_input(hidden_events, weights.w_out, dt)
        (out_events, _), out = burst_step_unsigned(i_s_out, no_input_out, never_out, out, p, dt)

        hidden_counts = hidden_counts + hidden_events
        out_counts = out_counts + out_events
    return hidden_counts, out_counts


def predict(out_counts: Tensor) -> Tensor:
    """The predicted class of each sample: the output neuron with the most events (§3.9.2).

    out_counts: (batch, n_out). Returns (batch,) class indices. If several neurons tie, the lowest index wins,
    so a network whose outputs are all silent predicts class 0 for everything.
    """
    return out_counts.argmax(dim=1)


# --- Stage 2: the same pass, with learning -----------------------------------------------------------------------
def feedback_weights(w_out: Tensor, p: LearningParameters, between_hidden: bool = False) -> Tensor:
    """Weights from the output layer's bursts onto the hidden dendrites, shaped (n_hidden, n_out).

    "symmetric": the transpose of the forward weights, times feedback_scale (§3.7). A hidden neuron hears back
    from each output neuron through the same weight it uses to talk to it. This is what lets the feedback carry
    the same information as backpropagation's backward pass, and it's the part that is hard to justify
    biologically (the "weight transport" problem), which feedback alignment later relaxes.
    """
    if p.feedback != "symmetric":
        raise ValueError(f"unknown feedback {p.feedback!r}: expected 'symmetric'")
    n_higher, n_lower = w_out.shape
    if between_hidden and p.feedback_scale_hidden is not None:
        scale = p.feedback_scale_hidden
    elif p.feedback_scale is not None:
        scale = p.feedback_scale
    elif p.feedback_rule == "higher_over_lower":
        scale = n_higher / n_lower
    elif p.feedback_rule == "lower_over_higher":
        scale = n_lower / n_higher
    else:
        raise ValueError(
            f"unknown feedback_rule {p.feedback_rule!r}: expected 'higher_over_lower' or 'lower_over_higher'"
        )
    return scale * w_out.T


def run_training(
    spikes: Tensor,  # (n_steps, batch, n_in) input event trains, from encoders.poisson_spikes
    labels: Tensor,  # (batch,) class of each sample
    weights: Weights,
    cfg: RunConfig,
    generator: torch.Generator | None = None,
) -> tuple[Weights, Tensor, Tensor]:
    """Present one batch of encoded samples with learning switched on (§3.9.1).

    Returns (new_weights, hidden_counts, out_counts). The counts are as in run_inference. `weights` itself is
    not modified.

    The teaching signal is on and the weights change at every timestep of the sample. With a batch of more than
    one sample, every sample sees the same weights and their weight changes are averaged (architecture §4).
    `generator` supplies the random numbers that decide which events become bursts.
    """
    learn, teach, p, dt = cfg.learning, cfg.teaching, cfg.neuron, cfg.dt
    if learn.model not in ("signed", "unsigned"):
        raise ValueError(f"unknown model {learn.model!r}: expected 'signed' or 'unsigned'")
    signed = learn.model == "signed"
    if learn.unsigned_feedback != "bursts":
        raise ValueError(
            "reference.run_training only implements unsigned_feedback='bursts': use layered.py"
        )
    w_hidden, w_out = weights
    n_steps, batch, n_in = spikes.shape
    n_hidden, n_out = w_hidden.shape[0], w_out.shape[0]

    # Everything starts at rest for a new sample (§3.9.1).
    hidden, out = rest_state(batch, n_hidden), rest_state(batch, n_out)
    input_trace = torch.zeros(
        batch, n_in
    )  # the input units' eligibility trace: they have no BurstState
    # The output's bursts from the previous step, waiting to arrive at the hidden dendrites. None yet.
    prev_out_bursts = (torch.zeros(batch, n_out), torch.zeros(batch, n_out))  # (positive, negative)
    hidden_counts, out_counts = torch.zeros(batch, n_hidden), torch.zeros(batch, n_out)
    # Target rate of every output neuron: high for the sample's class, low for the rest (§3.4.1).
    target = output_target_rates(labels, n_out, teach.rate_high, teach.rate_low)

    for t in range(n_steps):
        u_hidden = torch.rand(batch, n_hidden, generator=generator)
        u_out = torch.rand(batch, n_out, generator=generator)

        # --- Hidden layer ---
        # Soma: this step's input spikes (eq. 6).
        i_s_hidden = somatic_input(spikes[t], w_hidden, dt)
        # Dendrite: the output's bursts from the PREVIOUS step, through the feedback weights (eqs. 7-8), plus
        # the regulariser nudging each hidden neuron towards its target rate (eqs. 10, 12).
        b = feedback_weights(w_out, learn)
        if signed:
            i_fb = feedback_input_signed(prev_out_bursts[0], prev_out_bursts[1], b, dt)
        else:
            i_fb = feedback_input_unsigned(prev_out_bursts[0], b, dt)
        r = regularisation_signal(hidden.trace, teach.rate_hidden, teach.gamma_r)
        i_d_hidden = dendritic_input_hidden(i_fb, r)
        if signed:
            (hidden_events, hidden_plus, hidden_minus), hidden = burst_step_signed(
                i_s_hidden, i_d_hidden, u_hidden, hidden, p, dt
            )
        else:
            (hidden_events, hidden_bursts), hidden = burst_step_unsigned(
                i_s_hidden, i_d_hidden, u_hidden, hidden, p, dt
            )

        # --- Output layer ---
        # Soma: this step's hidden events (eq. 6).
        i_s_out = somatic_input(hidden_events, w_out, dt)
        # Dendrite: the teaching signal, from how far each output's rate is from its target (eqs. 9, 11).
        # out.trace is the rate estimate as it stood at the end of the previous step.
        i_d_out = teaching_signal(out.trace, target, teach.gamma_t)
        if signed:
            (out_events, out_plus, out_minus), out = burst_step_signed(
                i_s_out, i_d_out, u_out, out, p, dt
            )
        else:
            (out_events, out_bursts), out = burst_step_unsigned(i_s_out, i_d_out, u_out, out, p, dt)

        # --- Plasticity (eqs. 13-14) ---
        # Each weight changes by (its presynaptic neuron's trace) x (its postsynaptic neuron's burst signal).
        # The traces include this step's events.
        input_trace = trace_step(input_trace, spikes[t], dt, p.tau_trace)
        if signed:
            w_hidden = w_hidden + plasticity.signed_rule(
                input_trace, hidden_plus, hidden_minus, learn.eta
            )
            w_out = w_out + plasticity.signed_rule(hidden.trace, out_plus, out_minus, learn.eta)
            prev_out_bursts = (out_plus, out_minus)
        else:
            w_hidden = w_hidden + plasticity.unsigned_rule(
                input_trace, hidden_bursts, hidden_events, learn.eta, learn.p_baseline
            )
            w_out = w_out + plasticity.unsigned_rule(
                hidden.trace, out_bursts, out_events, learn.eta, learn.p_baseline
            )
            prev_out_bursts = (out_bursts, prev_out_bursts[1])

        hidden_counts = hidden_counts + hidden_events
        out_counts = out_counts + out_events
    return Weights(w_hidden, w_out), hidden_counts, out_counts
