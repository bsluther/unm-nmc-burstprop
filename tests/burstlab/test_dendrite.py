"""Tests defining the dendritic compartment (burstlab/dendrite.py). AI DISCLOSURE: written by Claude Opus.

Hand-worked values for each function, then Norse's li_box_feed_forward_step as the oracle for the step
(architecture §3). The signed model's reset has no Norse counterpart and is tested by hand.
"""

import torch
from norse.torch.functional.leaky_integrator_box import (
    LIBoxParameters,
    LIBoxState,
    li_box_feed_forward_step,
)

from burstlab import dendrite

DT, TAU = 1e-3, 10e-3


# --- Eq. 5: integration ------------------------------------------------------------------------------------------


def test_initial_state_is_rest_with_the_shape_of_like():
    like = torch.ones(4, 7, dtype=torch.float64)
    state = dendrite.initial_dendrite_state(like)
    assert state.v.shape == like.shape and state.v.dtype == like.dtype
    assert (state.v == 0).all()


def test_integrate_decays_without_input_and_has_no_threshold():
    v = torch.tensor([5.0, -3.0])  # far past the soma's threshold of 1: nothing fires or resets here
    torch.testing.assert_close(dendrite.dendrite_integrate(v, torch.zeros(2), DT, TAU), v * (1 - DT / TAU))


def test_integrate_approaches_a_constant_input_of_either_sign():
    v = torch.zeros(2)
    for _ in range(200):
        v = dendrite.dendrite_integrate(v, torch.tensor([0.36, -2.0]), DT, TAU)
    torch.testing.assert_close(v, torch.tensor([0.36, -2.0]))


def test_step_returns_the_new_potential_and_a_fresh_state():
    state = dendrite.DendriteState(v=torch.tensor([0.5]))
    v, new = dendrite.dendrite_step(torch.tensor([1.5]), state, dendrite.DendriteParameters(), DT)
    torch.testing.assert_close(v, torch.tensor([0.6]))  # 0.5 + 0.1 * (1.5 - 0.5)
    torch.testing.assert_close(new.v, v)
    torch.testing.assert_close(state.v, torch.tensor([0.5]))  # the old state is untouched


def test_step_matches_norse_li_box():
    g = torch.Generator().manual_seed(0)
    steps, shape = 300, (4, 5)
    i_tilde = torch.randn(steps, *shape, generator=g)
    ours = dendrite.initial_dendrite_state(i_tilde[0])
    theirs = LIBoxState(v=torch.zeros(shape))
    p_norse = LIBoxParameters(tau_mem_inv=torch.tensor(1 / TAU), v_leak=torch.tensor(0.0))  # gotchas G6
    with torch.no_grad():
        for t in range(steps):
            v, ours = dendrite.dendrite_step(i_tilde[t], ours, dendrite.DendriteParameters(), DT)
            v_norse, theirs = li_box_feed_forward_step(i_tilde[t], theirs, p_norse, DT)
            torch.testing.assert_close(v, v_norse, atol=1e-6, rtol=0)


# --- Signed model: reset after a burst (§3.1.4) ------------------------------------------------------------------


def test_burst_reset_only_where_a_burst_fired():
    v = torch.tensor([0.8, -0.6, 0.4])
    b_plus = torch.tensor([1.0, 0.0, 0.0])
    b_minus = torch.tensor([0.0, 1.0, 0.0])
    reset = dendrite.dendrite_burst_reset(v, b_plus + b_minus, 0.0)
    torch.testing.assert_close(reset, torch.tensor([0.0, 0.0, 0.4]))


# --- Eqs. 7-8: feedback input ------------------------------------------------------------------------------------


def test_unsigned_feedback_sums_the_weights_of_the_higher_neurons_that_burst():
    b = torch.tensor([[1.0, 2.0], [10.0, 20.0], [100.0, 200.0]]) * 1e-4  # (n_lower = 3, n_higher = 2)
    bursts = torch.tensor([[0.0, 1.0]])  # (batch = 1, n_higher = 2)
    i_fb = dendrite.feedback_input_unsigned(bursts, b, DT)
    assert i_fb.shape == (1, 3)
    torch.testing.assert_close(i_fb * DT, torch.tensor([[2.0, 20.0, 200.0]]) * 1e-4)


def test_signed_feedback_is_positive_bursts_minus_negative_bursts():
    b = torch.tensor([[1.0, 2.0, 4.0]]) * 1e-4  # (n_lower = 1, n_higher = 3)
    b_plus = torch.tensor([[1.0, 0.0, 0.0]])
    b_minus = torch.tensor([[0.0, 0.0, 1.0]])
    i_fb = dendrite.feedback_input_signed(b_plus, b_minus, b, DT)
    torch.testing.assert_close(i_fb * DT, torch.tensor([[1.0 - 4.0]]) * 1e-4)


def test_signed_feedback_equals_unsigned_feedback_on_the_signed_train():
    g = torch.Generator().manual_seed(0)
    b = torch.randn(6, 4, generator=g)
    b_plus = (torch.rand(3, 4, generator=g) < 0.3).float()
    b_minus = (torch.rand(3, 4, generator=g) < 0.3).float() * (1 - b_plus)
    torch.testing.assert_close(
        dendrite.feedback_input_signed(b_plus, b_minus, b, DT),
        dendrite.feedback_input_unsigned(b_plus - b_minus, b, DT),
    )


def test_one_burst_of_weight_b_moves_v_d_by_b_over_tau():
    """Pins the same convention as soma.somatic_input: a burst is a pulse of height 1/dt (replication notes §5)."""
    w = 3e-4
    i_fb = dendrite.feedback_input_unsigned(torch.ones(1, 1), torch.tensor([[w]]), DT)
    v = dendrite.dendrite_integrate(torch.zeros(1, 1), i_fb, DT, TAU)
    torch.testing.assert_close(v, torch.tensor([[w / TAU]]))


# --- Eq. 12: hidden dendritic input ------------------------------------------------------------------------------


def test_hidden_dendritic_input_is_feedback_plus_regulariser():
    i_fb, r = torch.tensor([[0.2, -0.1]]), torch.tensor([[-1e-3, 4e-4]])
    torch.testing.assert_close(dendrite.dendritic_input_hidden(i_fb, r), i_fb + r)
