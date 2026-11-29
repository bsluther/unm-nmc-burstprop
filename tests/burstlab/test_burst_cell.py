"""Tests defining the two-compartment neuron step (burstlab/burst_cell.py). AI DISCLOSURE: written by Claude Opus.

The step composes pieces that have their own tests (soma, dendrite, bursts, traces), so these tests are about the
composition: the order of operations, what goes into the returned state, and the differences between the
unsigned and signed models. The last test checks both steps against the stand-in used by the XOR experiment.
"""

import pytest
import torch

from burstlab import bursts, dendrite, soma
from burstlab.burst_cell import BurstParameters, BurstState, burst_step_signed, burst_step_unsigned
from burstlab.traces import trace_step

DT = 1e-3
P = BurstParameters()


def gen(seed: int = 0) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def state(v_s, v_d, trace=None) -> BurstState:
    v_s, v_d = torch.tensor(v_s), torch.tensor(v_d)
    return BurstState(v_s, v_d, torch.zeros_like(v_s) if trace is None else torch.tensor(trace))


def random_drive(steps: int, shape: tuple[int, int], seed: int):
    """Somatic input strong enough to fire often, dendritic input of both signs, and uniform numbers."""
    g = gen(seed)
    i_s = 1.5 + torch.randn(steps, *shape, generator=g)
    i_d = 1.5 * torch.randn(steps, *shape, generator=g)
    u = torch.rand(steps, *shape, generator=g)
    return i_s, i_d, u


def rest(shape: tuple[int, int]) -> BurstState:
    z = torch.zeros(shape)
    return BurstState(z, z, z)


# --- Parameters --------------------------------------------------------------------------------------------------


def test_default_parameters_are_the_papers():
    assert P.soma == soma.SomaParameters() and P.dendrite == dendrite.DendriteParameters()
    assert (P.soma.tau_s, P.dendrite.tau_d, P.tau_trace) == (10e-3, 10e-3, 10e-3)


# --- One step by hand --------------------------------------------------------------------------------------------


def test_unsigned_step_by_hand():
    """Neuron 0 crosses threshold and bursts, neuron 1 crosses and doesn't burst, neuron 2 stays quiet."""
    s = state(v_s=[0.95, 0.95, 0.5], v_d=[0.0, 0.0, 0.0], trace=[0.0, 50.0, 50.0])
    i_s = torch.tensor([2.0, 2.0, 2.0])  # v_s -> 1.055, 1.055, 0.65
    i_d = torch.tensor([10.0, 10.0, 10.0])  # v_d -> 1.0, so p(burst) = sigmoid(1) = 0.731
    u = torch.tensor([0.5, 0.9, 0.0])
    (events, burst_train), new = burst_step_unsigned(i_s, i_d, u, s, P, DT)
    assert events.tolist() == [1.0, 1.0, 0.0]
    assert burst_train.tolist() == [1.0, 0.0, 0.0]  # neuron 2 has u < p but no event, so no burst
    torch.testing.assert_close(
        new.v_s, torch.tensor([0.0, 0.0, 0.65])
    )  # reset where an event fired
    torch.testing.assert_close(new.v_d, torch.tensor([1.0, 1.0, 1.0]))  # unsigned: never reset
    torch.testing.assert_close(
        new.trace, torch.tensor([100.0, 145.0, 45.0])
    )  # 0.9 * old + 100 * event


def test_signed_step_by_hand():
    """Neuron 0 emits a positive burst, neuron 1 a negative burst, neuron 2 an event without a burst."""
    s = state(v_s=[0.95, 0.95, 0.95], v_d=[0.0, 0.0, 0.0])
    i_s = torch.full((3,), 2.0)  # all three cross threshold
    i_d = torch.tensor(
        [10.0, -10.0, 10.0]
    )  # v_d -> 1, -1, 1, so p = tanh(1) = 0.762 for a +, -, + burst
    u = torch.tensor([0.5, 0.5, 0.9])
    (events, b_plus, b_minus), new = burst_step_signed(i_s, i_d, u, s, P, DT)
    assert events.tolist() == [1.0, 1.0, 1.0]
    assert b_plus.tolist() == [1.0, 0.0, 0.0]
    assert b_minus.tolist() == [0.0, 1.0, 0.0]
    torch.testing.assert_close(new.v_s, torch.zeros(3))
    # Signed: a burst of either sign resets the dendrite. An event that isn't a burst doesn't.
    torch.testing.assert_close(new.v_d, torch.tensor([0.0, 0.0, 1.0]))
    torch.testing.assert_close(new.trace, torch.full((3,), 100.0))


def test_bursts_are_sampled_from_the_dendritic_potential_after_this_steps_input():
    """Same state and same u: only this step's dendritic input differs, and it decides the burst."""
    s = state(v_s=[0.95], v_d=[0.0])
    i_s, u = torch.tensor([2.0]), torch.tensor([0.6])
    (_, burst_up), _ = burst_step_unsigned(
        i_s, torch.tensor([20.0]), u, s, P, DT
    )  # v_d = 2, p = 0.88
    (_, burst_down), _ = burst_step_unsigned(
        i_s, torch.tensor([-20.0]), u, s, P, DT
    )  # v_d = -2, p = 0.12
    assert burst_up.item() == 1.0 and burst_down.item() == 0.0


def test_the_dendrite_never_changes_the_events():
    """Feedback only labels events as bursts. Whether a neuron fires depends on the soma alone."""
    shape = (4, 30)
    i_s, i_d, u = random_drive(200, shape, seed=1)
    for step in (burst_step_unsigned, burst_step_signed):
        with_feedback, without = rest(shape), rest(shape)
        for t in range(200):
            out_a, with_feedback = step(i_s[t], i_d[t], u[t], with_feedback, P, DT)
            out_b, without = step(i_s[t], torch.zeros(shape), u[t], without, P, DT)
            assert torch.equal(out_a[0], out_b[0])
            torch.testing.assert_close(with_feedback.v_s, without.v_s)
            torch.testing.assert_close(with_feedback.trace, without.trace)


def test_the_input_state_is_not_modified():
    s = state(v_s=[0.95, 0.2], v_d=[0.3, -0.3], trace=[10.0, 20.0])
    before = [x.clone() for x in s]
    i = torch.tensor([2.0, 2.0])
    burst_step_unsigned(i, i, torch.zeros(2), s, P, DT)
    burst_step_signed(i, i, torch.zeros(2), s, P, DT)
    for now, was in zip(s, before):
        assert torch.equal(now, was)


# --- Over many steps: the composition matches the pieces ---------------------------------------------------------


@pytest.mark.parametrize("model", ["unsigned", "signed"])
def test_many_steps_match_the_separate_soma_dendrite_bursts_and_trace_functions(model):
    shape, steps = (8, 40), 300
    i_s, i_d, u = random_drive(steps, shape, seed=2)
    cell = rest(shape)
    soma_state = soma.initial_soma_state(i_s[0])
    dend_state = dendrite.initial_dendrite_state(i_s[0])
    trace = torch.zeros(shape)
    n_events = n_bursts = 0
    for t in range(steps):
        events, soma_state = soma.soma_step(i_s[t], soma_state, P.soma, DT)
        v_d, dend_state = dendrite.dendrite_step(i_d[t], dend_state, P.dendrite, DT)
        trace = trace_step(trace, events, DT, P.tau_trace)
        if model == "unsigned":
            expected = (events, bursts.sample_unsigned_bursts(events, v_d, u[t]))
            out, cell = burst_step_unsigned(i_s[t], i_d[t], u[t], cell, P, DT)
        else:
            b_plus, b_minus = bursts.sample_signed_bursts(events, v_d, u[t])
            expected = (events, b_plus, b_minus)
            v_d = dendrite.dendrite_burst_reset(v_d, b_plus + b_minus, P.dendrite.v_reset)
            dend_state = dendrite.DendriteState(v_d)
            out, cell = burst_step_signed(i_s[t], i_d[t], u[t], cell, P, DT)
        assert len(out) == len(expected)
        for got, want in zip(out, expected):
            assert torch.equal(got, want)
        torch.testing.assert_close(cell.v_s, soma_state.v)
        torch.testing.assert_close(cell.v_d, dend_state.v)
        torch.testing.assert_close(cell.trace, trace)
        n_events += int(events.sum())
        n_bursts += int(sum(o.sum() for o in out[1:]))
    assert n_events > 2000 and n_bursts > 500  # the comparison is not vacuous


def test_unsigned_bursts_are_a_subset_of_events_and_about_half_of_them_at_rest():
    """With no dendritic input, v_d stays 0 and each event bursts with probability sigmoid(0) = 0.5."""
    shape = (8, 50)
    i_s, _, u = random_drive(500, shape, seed=3)
    cell, n_events, n_bursts = rest(shape), 0, 0
    for t in range(500):
        (events, burst_train), cell = burst_step_unsigned(
            i_s[t], torch.zeros(shape), u[t], cell, P, DT
        )
        assert (burst_train <= events).all()
        n_events += int(events.sum())
        n_bursts += int(burst_train.sum())
    assert n_bursts / n_events == pytest.approx(0.5, abs=0.02)


def test_signed_bursts_are_events_never_both_signs_and_absent_at_rest():
    shape = (8, 50)
    i_s, i_d, u = random_drive(500, shape, seed=4)
    driven, silent = rest(shape), rest(shape)
    for t in range(500):
        (events, b_plus, b_minus), driven = burst_step_signed(i_s[t], i_d[t], u[t], driven, P, DT)
        assert (b_plus + b_minus <= events).all()  # each is an event, and never both at once
        assert (driven.v_d[(b_plus + b_minus) > 0] == 0).all()  # reset after either kind of burst
        (_, b_plus, b_minus), silent = burst_step_signed(
            i_s[t], torch.zeros(shape), u[t], silent, P, DT
        )
        assert (
            b_plus.sum() == 0 and b_minus.sum() == 0
        )  # v_d = 0: tanh(0) = 0, no bursts without an error


# --- Against the XOR experiment's stand-in -----------------------------------------------------------------------


@pytest.mark.parametrize("model", ["unsigned", "signed"])
def test_matches_the_xor_experiments_pyramidal_step(model):
    """experiments/xor_Payeur_fig4.pyramidal_step is the Claude-written stand-in these functions replace. With
    its background noise switched off and the same random numbers, the two must agree step for step."""
    xor = pytest.importorskip("burstlab.experiments.xor_Payeur_fig4")
    cfg = xor.XorConfig(rule=model, noise_mean=0.0, noise_std=0.0)
    shape, steps = (2, 30), 300
    i_s, i_d, _ = random_drive(steps, shape, seed=5)
    theirs = xor.initial_pyramidal_state(*shape)
    ours = rest(shape)
    g_theirs, g_ours = gen(9), gen(9)
    for t in range(steps):
        sig, theirs = xor.pyramidal_step(i_s[t], i_d[t], theirs, cfg, g_theirs)
        torch.randn(
            shape, generator=g_ours
        )  # pyramidal_step draws its (zeroed) noise first, then u
        u = torch.rand(shape, generator=g_ours)
        if model == "unsigned":
            (events, burst_train), ours = burst_step_unsigned(i_s[t], i_d[t], u, ours, P, DT)
            assert torch.equal(burst_train, sig["bursts"])
        else:
            (events, b_plus, b_minus), ours = burst_step_signed(i_s[t], i_d[t], u, ours, P, DT)
            assert torch.equal(b_plus, sig["bursts_plus"]) and torch.equal(
                b_minus, sig["bursts_minus"]
            )
        assert torch.equal(events, sig["events"])
        torch.testing.assert_close(ours.v_s, theirs.soma.v)
        torch.testing.assert_close(ours.v_d, theirs.v_d, atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(ours.trace, theirs.trace)
