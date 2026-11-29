"""
Parameters, state, and behavior for a layer (or population) of Burstprop neurons.

Note: Norse uses the word "cell" to refer to a layer or population of neurons, inherited from
recurrent network lingo.
"""

from typing import NamedTuple

from torch import Tensor

from burstlab import bursts, dendrite, soma
from burstlab.dendrite import DendriteParameters
from burstlab.soma import SomaParameters
from burstlab.traces import trace_step


class BurstState(NamedTuple):
    """State of one layer of Burstprop neurons. Tensors are shaped (batch, neuron), so with a batch
    size of 32 and a layer of 100 neurons, a scalar state tensor is (32, 100).

    Attributes:
        v_s: Somatic potential.
        v_d: Dendritic potential.
        trace: Eligibility trace of this neuron, i.e. the exponential moving average of this
            neuron's events. Biologically each synapse would have a trace of presynaptic activity,
            duplicating information. We store one trace per neuron and share it across every synapse
            this neuron feeds into. Also acts as the rate estimate for the teacher and regularizer.
            Unit: Hz.
    """

    v_s: Tensor
    v_d: Tensor
    trace: Tensor


class BurstParameters(NamedTuple):
    """Parameters for a layer of Burstprop neurons.

    Attributes:
        soma: Soma parameters.
        dendrite: Dendrite parameters.
        tau_trace: Time constant of the eligibility trace.
    """

    soma: SomaParameters = SomaParameters()
    dendrite: DendriteParameters = DendriteParameters()
    tau_trace: float = 10e-3


def burst_step_unsigned(
    i_s: Tensor, i_d: Tensor, u: Tensor, state: BurstState, p: BurstParameters, dt: float
) -> tuple[tuple[Tensor, Tensor], BurstState]:
    """One timestep of a layer of unsigned Burstprop neurons (Stuck 2025, §3.1).

    The soma emits events independent of the dendritic compartment. The dendritic compartment just
    decides whether an emitted event becomes a burst.

    Order within the step: soma integrates, fires and resets; dendrite integrates; events are
    labelled as bursts; the trace is updated.

    Args:
        i_s: Input somatic current.
        i_d: Input dendritic current.
        u: Samples from a Uniform(0, 1) distribution used to choose if an event is a burst, given
            the burst probability. Provided by the caller for determinism.
        state: Previous state of the layer.
        p: Time constants, threshold and reset values, etc.
        dt: Time step.

    Returns:
        `(outputs, next_state)`. `outputs` is a tuple `(event_train, burst_train)`, each containing
        0/1 tensors shaped like `i_s`, typically (batch, n_neurons).
        `next_state` is the `BurstState` after this step.
    """
    # Evolve the somatic potential by integrating the input current via LIF dynamics.
    v_s = soma.soma_integrate(state.v_s, i_s, dt, p.soma.tau_s)
    # Emit events (spikes, could become bursts depending on dendritic compartment).
    event_train = soma.soma_fire(v_s, p.soma.v_th)
    # Reset somatic potential if we fired.
    v_s = soma.soma_reset(v_s, event_train, p.soma.v_reset)

    # Evolve the dendritic potential by LI dynamics. In the unsigned model, dendritic potential does
    # not reset.
    v_d = dendrite.dendrite_integrate(state.v_d, i_d, dt, p.dendrite.tau_d)
    # Events becomes bursts with probability determined by the dendritic compartment. Randomness is
    # provided by the caller in the form of u.
    burst_train = bursts.sample_unsigned_bursts(event_train, v_d, u)

    # Evolve the eligibility trace to approximate recent activity.
    trace = trace_step(state.trace, event_train, dt, p.tau_trace)

    next_state = BurstState(v_s, v_d, trace)
    return ((event_train, burst_train), next_state)


def burst_step_signed(
    i_s: Tensor, i_d: Tensor, u: Tensor, state: BurstState, p: BurstParameters, dt: float
) -> tuple[tuple[Tensor, Tensor, Tensor], BurstState]:
    """One timestep of a layer of signed Burstprop neurons (Stuck 2025, §3.1).

    The same as `burst_step_unsigned`, with two differences. An event can become a positive burst
    or a negative burst, depending on the sign of the dendritic potential, so there are two burst
    trains. And a burst of either sign resets the dendritic potential.

    Order within the step: soma integrates, fires and resets; dendrite integrates; events are
    labelled as positive or negative bursts; the dendrite resets where a burst fired; the trace is
    updated.

    Args:
        i_s: Input somatic current.
        i_d: Input dendritic current.
        u: Samples from a Uniform(0, 1) distribution used to choose if an event is a burst, given
            the burst probability. Provided by the caller for determinism.
        state: Previous state of the layer.
        p: Time constants, threshold and reset values, etc.
        dt: Time step.

    Returns:
        `(outputs, next_state)`. `outputs` is a tuple
        `(event_train, burst_train_pos, burst_train_neg)`, each containing 0/1 tensors shaped like
        `i_s`, typically (batch, n_neurons). A neuron never has both kinds of burst in one step.
        `next_state` is the `BurstState` after this step.
    """
    # The soma is identical to the unsigned model.
    v_s = soma.soma_integrate(state.v_s, i_s, dt, p.soma.tau_s)
    event_train = soma.soma_fire(v_s, p.soma.v_th)
    v_s = soma.soma_reset(v_s, event_train, p.soma.v_reset)

    v_d = dendrite.dendrite_integrate(state.v_d, i_d, dt, p.dendrite.tau_d)
    # Difference 1: two burst trains. The sign of v_d picks the kind of burst, and its size sets
    # the probability, tanh(|v_d|). At v_d = 0 there are no bursts at all.
    burst_train_pos, burst_train_neg = bursts.sample_signed_bursts(event_train, v_d, u)
    # Difference 2: the dendritic potential resets after a burst of either kind. At most one of the
    # two trains is 1 for a given neuron, so their sum is a 0/1 mask of "any burst".
    v_d = dendrite.dendrite_burst_reset(v_d, burst_train_pos + burst_train_neg, p.dendrite.v_reset)

    trace = trace_step(state.trace, event_train, dt, p.tau_trace)

    next_state = BurstState(v_s, v_d, trace)
    return ((event_train, burst_train_pos, burst_train_neg), next_state)
