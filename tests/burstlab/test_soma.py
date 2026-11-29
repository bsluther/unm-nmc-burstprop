"""Tests defining the somatic compartment (burstlab/soma.py). AI DISCLOSURE: written by Claude Opus.

The pytest version of experiments/somaTest.py: hand-worked values for each function, then Norse's
lif_box_feed_forward_step as the oracle for the full step (architecture §3).
"""

import torch
from norse.torch.functional.lif_box import (
    LIFBoxFeedForwardState,
    LIFBoxParameters,
    lif_box_feed_forward_step,
)

from burstlab import soma

DT, TAU = 1e-3, 10e-3


# --- Rescaling (definitions under eq. 2) -------------------------------------------------------------------------


def test_dimensionless_voltage_is_zero_at_rest_and_one_at_threshold():
    e_l, v_th = -70e-3, -50e-3
    v = torch.tensor([e_l, v_th, -60e-3])
    torch.testing.assert_close(soma.dimensionless_voltage(v, e_l, v_th), torch.tensor([0.0, 1.0, 0.5]))


def test_dimensionless_current_of_one_is_the_rheobase():
    """I~_s = 1 is the constant input that drives v to exactly threshold: I_s = g_L (V_th - E_L)."""
    g_l, e_l, v_th = 10e-9, -70e-3, -50e-3
    i_s = torch.tensor([g_l * (v_th - e_l)])
    torch.testing.assert_close(soma.dimensionless_current(i_s, g_l, e_l, v_th), torch.ones(1))


# --- Eq. 3: integration ------------------------------------------------------------------------------------------


def test_initial_state_is_rest_with_the_shape_of_like():
    like = torch.ones(4, 7, dtype=torch.float64)
    state = soma.initial_soma_state(like)
    assert state.v.shape == like.shape and state.v.dtype == like.dtype
    assert (state.v == 0).all()


def test_integrate_decays_by_one_minus_dt_over_tau_without_input():
    v = torch.tensor([0.5, -0.2])
    torch.testing.assert_close(soma.soma_integrate(v, torch.zeros(2), DT, TAU), v * (1 - DT / TAU))


def test_integrate_approaches_a_constant_input():
    v = torch.zeros(1)
    for _ in range(200):  # 20 time constants
        v = soma.soma_integrate(v, torch.tensor([0.8]), DT, TAU)
    torch.testing.assert_close(v, torch.tensor([0.8]))


# --- Eq. 2: fire and reset ---------------------------------------------------------------------------------------


def test_fire_uses_greater_or_equal_and_keeps_dtype():
    v = torch.tensor([0.99, 1.0, 1.01], dtype=torch.float64)
    events = soma.soma_fire(v, 1.0)
    assert events.dtype == v.dtype
    assert events.tolist() == [0.0, 1.0, 1.0]  # the paper's >=; Norse's > would give [0, 0, 1] (gotchas G4)


def test_reset_only_where_an_event_fired():
    v = torch.tensor([0.3, 1.2, 1.0])
    events = torch.tensor([0.0, 1.0, 1.0])
    torch.testing.assert_close(soma.soma_reset(v, events, 0.0), torch.tensor([0.3, 0.0, 0.0]))


def test_step_emits_the_event_on_the_step_that_crosses_threshold_and_returns_the_reset_state():
    state = soma.SomaState(v=torch.tensor([0.95, 0.5]))
    events, new = soma.soma_step(torch.tensor([2.0, 2.0]), state, soma.SomaParameters(), DT)
    # 0.95 + 0.1 * (2 - 0.95) = 1.055 -> fires and resets.  0.5 + 0.1 * (2 - 0.5) = 0.65 -> quiet.
    assert events.tolist() == [1.0, 0.0]
    torch.testing.assert_close(new.v, torch.tensor([0.0, 0.65]))
    torch.testing.assert_close(state.v, torch.tensor([0.95, 0.5]))  # the old state is untouched


# --- Norse oracle ------------------------------------------------------------------------------------------------


def test_step_matches_norse_lif_box():
    g = torch.Generator().manual_seed(0)
    steps, shape = 500, (8, 20)
    i_tilde = 1.5 + torch.randn(steps, *shape, generator=g)  # some neurons fire often, some never
    ours = soma.initial_soma_state(i_tilde[0])
    theirs = LIFBoxFeedForwardState(v=torch.zeros(shape))
    p_norse = LIFBoxParameters()  # defaults are the paper's: 10 ms, rest 0, threshold 1, reset 0
    n_events = 0
    with torch.no_grad():  # gotchas G8
        for t in range(steps):
            z, ours = soma.soma_step(i_tilde[t], ours, soma.SomaParameters(), DT)
            z_norse, theirs = lif_box_feed_forward_step(i_tilde[t], theirs, p_norse, DT)
            assert torch.equal(z, z_norse)
            torch.testing.assert_close(ours.v, theirs.v, atol=1e-5, rtol=0)
            n_events += int(z.sum())
    assert n_events > 1000  # the comparison is not vacuous


# --- Eq. 6: somatic input ----------------------------------------------------------------------------------------


def test_somatic_input_sums_the_weights_of_the_inputs_that_spiked():
    weights = torch.tensor([[1.0, 2.0, 4.0], [10.0, 20.0, 40.0]]) * 1e-3  # (n_post = 2, n_pre = 3)
    events = torch.tensor([[1.0, 0.0, 1.0]])  # (batch = 1, n_pre = 3)
    i_tilde = soma.somatic_input(events, weights, DT)
    assert i_tilde.shape == (1, 2)
    torch.testing.assert_close(i_tilde * DT, torch.tensor([[5.0, 50.0]]) * 1e-3)


def test_one_spike_of_weight_w_moves_v_by_w_over_tau():
    """Pins Dan's convention (b): a spike is a pulse of height 1/dt (replication notes §5). If the convention
    changes, this is the test to change with it."""
    w = 2e-3
    i_tilde = soma.somatic_input(torch.ones(1, 1), torch.tensor([[w]]), DT)
    v = soma.soma_integrate(torch.zeros(1, 1), i_tilde, DT, TAU)
    torch.testing.assert_close(v, torch.tensor([[w / TAU]]))
