"""Tests defining the teaching signal and hidden regulariser (burstlab/teachingSig_hiddenTR.py).
AI DISCLOSURE: written by Claude Opus.

The sign tests pin architecture §12 (bursts potentiate): a unit below its target rate gets a positive dendritic
input. That is the opposite sign from Stuck's printed eqs. 9-10.
"""

import torch

from burstlab import teachingSig_hiddenTR as teaching
from burstlab.traces import trace_step

DT, TAU = 1e-3, 10e-3
P = teaching.TeachingParameters()


# --- Rate estimate -----------------------------------------------------------------------------------------------


def test_initial_rate_is_zero_with_the_shape_of_like():
    like = torch.ones(4, 10, dtype=torch.float64)
    state = teaching.initial_rate_state(like)
    assert state.rate.shape == like.shape and state.rate.dtype == like.dtype
    assert (state.rate == 0).all()


def test_rate_estimate_step_is_the_eligibility_trace_filter():
    g = torch.Generator().manual_seed(0)
    rate = 100 * torch.rand(3, 5, generator=g)
    events = (torch.rand(3, 5, generator=g) < 0.2).float()
    out, new = teaching.rate_estimate_step(events, teaching.RateState(rate), P, DT)
    expected = trace_step(rate, events, DT, P.tau)
    torch.testing.assert_close(out, expected)
    torch.testing.assert_close(new.rate, expected)


# --- Target rates ------------------------------------------------------------------------------------------------


def test_output_targets_are_high_for_the_label_and_low_elsewhere():
    targets = teaching.output_target_rates(torch.tensor([2, 0]), 4, 200.0, 20.0)
    assert targets.is_floating_point()
    torch.testing.assert_close(
        targets, torch.tensor([[20.0, 20.0, 200.0, 20.0], [200.0, 20.0, 20.0, 20.0]])
    )


def test_output_targets_sum_to_380_hz_per_sample_for_ten_classes():
    targets = teaching.output_target_rates(torch.arange(10), 10, P.rate_high, P.rate_low)
    torch.testing.assert_close(targets.sum(dim=1), torch.full((10,), 380.0))


def test_hidden_targets_are_one_constant():
    targets = teaching.hidden_target_rates(torch.zeros(2, 5), P.rate_hidden)
    torch.testing.assert_close(targets, torch.full((2, 5), 20.0))


# --- Eqs. 9-10: the signals --------------------------------------------------------------------------------------


def test_teaching_signal_values_from_the_docstring():
    rate = torch.tensor([[0.0, 200.0, 100.0]])
    target = torch.tensor([[200.0, 200.0, 20.0]])
    t = teaching.teaching_signal(rate, target, P.gamma_t)
    torch.testing.assert_close(t, torch.tensor([[0.4, 0.0, -0.16]]))


def test_sign_convention_a_unit_below_target_gets_a_positive_signal():
    rate = torch.tensor([10.0, 30.0])
    target = torch.tensor([20.0, 20.0])
    for signal in (teaching.teaching_signal(rate, target, P.gamma_t),
                   teaching.regularisation_signal(rate, target, P.gamma_r)):  # fmt: skip
        assert signal[0] > 0  # below target: "increase my rate"
        assert signal[1] < 0  # above target: "decrease my rate"


def test_signals_are_minus_gamma_times_the_gradient_of_the_squared_error():
    """Eqs. 9-10 define T and R as gamma * d eps / d rate. Ours carry the opposite sign (architecture §12)."""
    rate = torch.tensor([0.0, 50.0, 250.0], requires_grad=True)
    target = torch.tensor([200.0, 20.0, 200.0])
    (grad,) = torch.autograd.grad(teaching.squared_error(rate, target).sum(), rate)
    torch.testing.assert_close(teaching.teaching_signal(rate.detach(), target, P.gamma_t), -P.gamma_t * grad)
    torch.testing.assert_close(
        teaching.regularisation_signal(rate.detach(), target, P.gamma_r), -P.gamma_r * grad
    )


def test_regulariser_accepts_a_float_target_and_is_much_weaker_than_the_teacher():
    rate = torch.full((2, 3), 100.0)
    r = teaching.regularisation_signal(rate, P.rate_hidden, P.gamma_r)
    torch.testing.assert_close(r, torch.full((2, 3), -1.6e-3))
    torch.testing.assert_close(r, teaching.regularisation_signal(rate, torch.full((2, 3), 20.0), P.gamma_r))
    t = teaching.teaching_signal(rate, torch.full((2, 3), 20.0), P.gamma_t)
    torch.testing.assert_close(r / t, torch.full((2, 3), P.gamma_r / P.gamma_t))


# --- Composed steps: the signal comes from the previous step's rate ----------------------------------------------


def test_teacher_step_uses_the_old_rate_then_adds_this_steps_events():
    target = teaching.output_target_rates(torch.tensor([1]), 3, P.rate_high, P.rate_low)
    state = teaching.RateState(torch.tensor([[50.0, 50.0, 50.0]]))
    events = torch.tensor([[1.0, 1.0, 0.0]])
    t, new = teaching.teacher_step(events, target, state, P, DT)
    torch.testing.assert_close(t, 2 * P.gamma_t * (target - state.rate))  # not affected by `events`
    torch.testing.assert_close(new.rate, trace_step(state.rate, events, DT, P.tau))


def test_regulariser_step_uses_the_old_rate_then_adds_this_steps_events():
    state = teaching.RateState(torch.tensor([[0.0, 100.0]]))
    events = torch.tensor([[1.0, 0.0]])
    r, new = teaching.regulariser_step(events, state, P, DT)
    torch.testing.assert_close(r, torch.tensor([[4e-4, -1.6e-3]]))
    torch.testing.assert_close(new.rate, trace_step(state.rate, events, DT, P.tau))


def test_a_silent_correct_output_starts_with_the_largest_teaching_signal():
    """From rest (0 Hz) every output is below target, so T > 0 everywhere, largest for the correct class."""
    target = teaching.output_target_rates(torch.tensor([3]), 10, P.rate_high, P.rate_low)
    t, _ = teaching.teacher_step(torch.zeros(1, 10), target, teaching.initial_rate_state(target), P, DT)
    assert (t > 0).all()
    assert t.argmax().item() == 3
    torch.testing.assert_close(t.max(), torch.tensor(0.4))
