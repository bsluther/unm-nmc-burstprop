"""Tests for the layered network (burstlab/layered.py). AI DISCLOSURE: written by Claude Opus.

The central tests hold layered.py to reference.py: with one hidden layer and the same seed, the general loop
must reproduce the hand-written one exactly (architecture §6). The rest covers what depth adds.
"""

import pytest
import torch

from burstlab import layered, reference
from burstlab.encoders import poisson_spikes

DT = 1e-3


def gen(seed: int = 0) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def batch_of_spikes(n_in=50, batch=4, seed=1):
    spikes = poisson_spikes(torch.full((batch, n_in), 100.0), 100, DT, gen(seed))
    return spikes, torch.arange(batch) % 5


# --- Exact equivalence with the reference network (one hidden layer) ---------------------------------------------

ONE_HIDDEN = reference.NetworkParameters(n_in=50, n_hidden=20, n_out=5, gain=0.03)
SAME_AS_LAYERED = layered.LayeredNetworkParameters(n_in=50, hidden_sizes=(20,), n_out=5, gain=0.03)


def test_one_hidden_layer_gives_the_reference_networks_initial_weights():
    ref = reference.init_weights(ONE_HIDDEN, gen(3))
    for p in (ONE_HIDDEN, SAME_AS_LAYERED):  # init_weights accepts either kind of parameters
        w = layered.init_weights(p, gen(3))
        assert len(w) == 2
        assert torch.equal(w[0], ref.w_hidden) and torch.equal(w[1], ref.w_out)


def test_one_hidden_layer_inference_is_identical_to_the_reference_network():
    spikes, _ = batch_of_spikes()
    ref = reference.init_weights(ONE_HIDDEN, gen())
    ref_hidden, ref_out = reference.run_inference(spikes, ref)
    hidden, out = layered.run_inference(spikes, list(ref))
    assert torch.equal(hidden, ref_hidden) and torch.equal(out, ref_out)
    assert out.sum() > 0


@pytest.mark.parametrize("model", ["signed", "unsigned"])
@pytest.mark.parametrize("feedback_scale", [None, 1.0])
def test_one_hidden_layer_training_is_identical_to_the_reference_network(model, feedback_scale):
    """Same weights, same spikes, same seed: the same weights afterwards, bit for bit. Run for several batches
    in a row, so that differences can't hide in a first step from rest."""
    learning = reference.LearningParameters(model=model, eta=1e-6, feedback_scale=feedback_scale)
    cfg = reference.RunConfig(network=ONE_HIDDEN, learning=learning)
    ref = reference.init_weights(ONE_HIDDEN, gen())
    ours = list(ref)
    g_ref, g_ours = gen(7), gen(7)
    for k in range(3):
        spikes, labels = batch_of_spikes(seed=10 + k)
        ref, ref_hidden, ref_out = reference.run_training(spikes, labels, ref, cfg, g_ref)
        ours, (hidden, out) = layered.run_training(spikes, labels, ours, cfg, g_ours)
        assert torch.equal(ours[0], ref.w_hidden) and torch.equal(ours[1], ref.w_out)
        assert torch.equal(hidden, ref_hidden) and torch.equal(out, ref_out)
    start = reference.init_weights(ONE_HIDDEN, gen())
    assert not torch.equal(ours[0], start.w_hidden)  # and it did learn something


# --- What depth adds -----------------------------------------------------------------------------------------

DEEP = layered.LayeredNetworkParameters(n_in=50, hidden_sizes=(30, 20, 15), n_out=5, gain=0.05)


def deep_cfg(model="signed", **learning) -> reference.RunConfig:
    return reference.RunConfig(
        network=DEEP, learning=reference.LearningParameters(model=model, eta=1e-6, **learning)
    )


def test_layer_sizes_and_weight_shapes():
    assert layered.layer_sizes(DEEP) == (50, 30, 20, 15, 5)
    assert layered.layer_sizes(reference.NetworkParameters()) == (784, 100, 10)
    w = layered.init_weights(DEEP, gen())
    assert [tuple(m.shape) for m in w] == [(30, 50), (20, 30), (15, 20), (5, 15)]  # (post, pre)
    torch.testing.assert_close(w[1].std(), torch.tensor(0.05 / 30**0.5), rtol=0.1, atol=0)


def test_inference_counts_every_layer_and_all_of_them_fire():
    spikes, _ = batch_of_spikes()
    counts = layered.run_inference(spikes, layered.init_weights(DEEP, gen()))
    assert [tuple(c.shape) for c in counts] == [(4, 30), (4, 20), (4, 15), (4, 5)]
    assert all(c.sum() > 0 for c in counts)


@pytest.mark.parametrize("model", ["signed", "unsigned"])
def test_with_a_learning_rate_of_zero_deep_training_is_the_forward_pass(model):
    spikes, labels = batch_of_spikes()
    weights = layered.init_weights(DEEP, gen())
    cfg = deep_cfg(model)._replace(learning=reference.LearningParameters(model=model, eta=0.0))
    after, counts = layered.run_training(spikes, labels, weights, cfg, gen(2))
    for a, b in zip(after, weights):
        assert torch.equal(a, b)
    for got, want in zip(counts, layered.run_inference(spikes, weights)):
        assert torch.equal(got, want)


@pytest.mark.parametrize("model", ["signed", "unsigned"])
def test_deep_training_changes_every_weight_matrix_without_touching_the_ones_passed_in(model):
    spikes, labels = batch_of_spikes(batch=8)
    weights = layered.init_weights(DEEP, gen())
    copies = [w.clone() for w in weights]
    after, _ = layered.run_training(
        spikes, labels, weights, deep_cfg(model, feedback_scale=1.0), gen(2)
    )
    for new, old, copy in zip(after, weights, copies):
        assert not torch.equal(new, old)
        assert torch.equal(old, copy)


def test_the_error_reaches_the_bottom_layer_only_through_every_layer_above_it():
    """Signed model, regulariser off. A hidden layer's weights change only if bursts arrive from above. Cutting
    the feedback (scale 0) must freeze every hidden layer's incoming weights, and leave only the top matrix
    learning, since the output layer hears the teacher directly."""
    spikes, labels = batch_of_spikes(batch=8)
    weights = layered.init_weights(DEEP, gen())
    no_regulariser = reference.TeachingParameters(gamma_r=0.0)
    cut = deep_cfg(feedback_scale=0.0)._replace(teaching=no_regulariser)
    after, _ = layered.run_training(spikes, labels, weights, cut, gen(2))
    assert all(torch.equal(a, w) for a, w in zip(after[:-1], weights[:-1]))
    assert not torch.equal(after[-1], weights[-1])
    connected = deep_cfg(feedback_scale=1.0)._replace(teaching=no_regulariser)
    after, _ = layered.run_training(spikes, labels, weights, connected, gen(2))
    assert all(not torch.equal(a, w) for a, w in zip(after, weights))


def test_same_seed_gives_the_same_deep_training_result():
    spikes, labels = batch_of_spikes()
    weights = layered.init_weights(DEEP, gen())
    a, _ = layered.run_training(spikes, labels, weights, deep_cfg(), gen(5))
    b, _ = layered.run_training(spikes, labels, weights, deep_cfg(), gen(5))
    assert all(torch.equal(x, y) for x, y in zip(a, b))


# --- Options beyond the paper's text -----------------------------------------------------------------------------


def test_feedback_scale_hidden_applies_between_hidden_layers_only():
    learn = reference.LearningParameters(feedback_scale=1.0, feedback_scale_hidden=0.25)
    w = torch.randn(20, 30, generator=gen())
    torch.testing.assert_close(
        reference.feedback_weights(w, learn, between_hidden=True), 0.25 * w.T
    )
    torch.testing.assert_close(
        reference.feedback_weights(w, learn), w.T
    )  # into the top hidden layer
    unset = reference.LearningParameters(feedback_scale=1.0)
    torch.testing.assert_close(reference.feedback_weights(w, unset, between_hidden=True), w.T)


def test_feedback_scale_hidden_changes_lower_layers_but_not_a_one_hidden_layer_network():
    spikes, labels = batch_of_spikes(batch=8)
    weights = layered.init_weights(DEEP, gen())
    same = deep_cfg(feedback_scale=1.0)
    damped = deep_cfg(feedback_scale=1.0, feedback_scale_hidden=0.1)
    a, _ = layered.run_training(spikes, labels, weights, same, gen(2))
    b, _ = layered.run_training(spikes, labels, weights, damped, gen(2))
    assert not torch.equal(
        a[0], b[0]
    )  # the bottom layer hears the layers above through a hidden-hidden link
    one = reference.RunConfig(network=ONE_HIDDEN, learning=same.learning)
    one_damped = reference.RunConfig(network=ONE_HIDDEN, learning=damped.learning)
    w1 = layered.init_weights(ONE_HIDDEN, gen())
    c, _ = layered.run_training(spikes, labels, w1, one, gen(2))
    d, _ = layered.run_training(spikes, labels, w1, one_damped, gen(2))
    assert all(torch.equal(x, y) for x, y in zip(c, d))


def test_unsigned_feedback_minus_baseline_averages_zero_when_there_is_no_error():
    """At rest every event bursts with probability 0.5, so B - 0.5 S has mean zero, where B has mean 0.5 S."""
    g = gen()
    events = (torch.rand(2000, 50, generator=g) < 0.3).float()
    burst_train = events * (torch.rand(2000, 50, generator=g) < 0.5).float()
    above = layered.LayerSignals(events, burst_train, torch.zeros_like(events))
    b = torch.rand(20, 50, generator=g)  # all-positive feedback weights, so a baseline can't hide
    plain = reference.LearningParameters(model="unsigned")
    minus = plain._replace(unsigned_feedback="bursts_minus_baseline")
    raw = layered.feedback_input(False, above, b, DT, plain).mean()
    centred = layered.feedback_input(False, above, b, DT, minus).mean()
    assert raw > 1000 and abs(centred) < 0.05 * raw
    with pytest.raises(ValueError, match="unknown unsigned_feedback"):
        layered.feedback_input(False, above, b, DT, plain._replace(unsigned_feedback="x"))


def test_reference_network_refuses_options_it_does_not_implement():
    spikes, labels = batch_of_spikes()
    learn = reference.LearningParameters(
        model="unsigned", unsigned_feedback="bursts_minus_baseline"
    )
    cfg = reference.RunConfig(network=ONE_HIDDEN, learning=learn)
    with pytest.raises(ValueError, match="use layered.py"):
        reference.run_training(spikes, labels, reference.init_weights(ONE_HIDDEN, gen()), cfg)
    layered.run_training(
        spikes, labels, layered.init_weights(ONE_HIDDEN, gen()), cfg, gen(1)
    )  # runs
