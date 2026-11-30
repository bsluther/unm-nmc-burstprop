"""Tests for the hand-written reference network (burstlab/reference.py). AI DISCLOSURE: written by Claude Opus."""

import json

import pytest
import torch

from burstlab import reference, soma
from burstlab.encoders import poisson_spikes

DT = 1e-3


def gen(seed: int = 0) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


# --- init_weights ------------------------------------------------------------------------------------------------


def test_default_network_is_the_papers_784_100_10_with_gain_0_02():
    assert reference.NetworkParameters() == (784, 100, 10, 0.02)


def test_weights_have_the_layout_of_nn_linear():
    w = reference.init_weights(generator=gen())
    assert w.w_hidden.shape == (100, 784)  # (post, pre)
    assert w.w_out.shape == (10, 100)


def test_weights_are_zero_mean_with_std_gain_over_sqrt_n_pre():
    p = reference.NetworkParameters(n_in=400, n_hidden=2500, n_out=1000, gain=0.5)
    w = reference.init_weights(p, gen())
    assert abs(w.w_hidden.mean().item()) < 1e-4 and abs(w.w_out.mean().item()) < 1e-4
    torch.testing.assert_close(w.w_hidden.std(), torch.tensor(0.5 / 20), rtol=0.01, atol=0)
    torch.testing.assert_close(w.w_out.std(), torch.tensor(0.5 / 50), rtol=0.01, atol=0)


def test_same_seed_gives_the_same_weights():
    a, b = reference.init_weights(generator=gen(3)), reference.init_weights(generator=gen(3))
    assert torch.equal(a.w_hidden, b.w_hidden) and torch.equal(a.w_out, b.w_out)


# --- RunConfig ---------------------------------------------------------------------------------------------------


def test_config_dict_is_plain_nested_data_that_json_can_store():
    cfg = reference.RunConfig(network=reference.NetworkParameters(gain=0.03), seed=7)
    d = config_dict_roundtrip(cfg)
    assert d["network"] == {"n_in": 784, "n_hidden": 100, "n_out": 10, "gain": 0.03}
    assert d["encoder"]["normalization"] == "mean_clip"
    assert d["neuron"]["soma"]["tau_s"] == 10e-3 and d["neuron"]["dendrite"]["tau_d"] == 10e-3
    assert (d["dt"], d["n_steps"], d["seed"]) == (1e-3, 100, 7)


def config_dict_roundtrip(cfg) -> dict:
    return json.loads(json.dumps(reference.config_dict(cfg)))


# --- run_inference -----------------------------------------------------------------------------------------------


def small_net(gain=0.02, seed=0):
    p = reference.NetworkParameters(n_in=50, n_hidden=20, n_out=5, gain=gain)
    return reference.init_weights(p, gen(seed))


def test_counts_have_one_entry_per_neuron_and_are_whole_numbers_within_the_sample_length():
    spikes = poisson_spikes(torch.full((3, 50), 100.0), 100, DT, gen(1))
    hidden_counts, out_counts = reference.run_inference(spikes, small_net())
    assert hidden_counts.shape == (3, 20) and out_counts.shape == (3, 5)
    for counts in (hidden_counts, out_counts):
        assert (counts == counts.round()).all() and counts.min() >= 0 and counts.max() <= 100
    assert hidden_counts.sum() > 0  # the network is actually firing


def test_no_input_spikes_means_no_events():
    hidden_counts, out_counts = reference.run_inference(torch.zeros(100, 2, 50), small_net())
    assert hidden_counts.sum() == 0 and out_counts.sum() == 0


def test_samples_in_a_batch_do_not_affect_each_other():
    spikes = poisson_spikes(torch.full((4, 50), 100.0), 100, DT, gen(2))
    net = small_net()
    together = reference.run_inference(spikes, net)
    for k in range(4):
        alone = reference.run_inference(spikes[:, k : k + 1], net)
        assert torch.equal(alone[0][0], together[0][k]) and torch.equal(alone[1][0], together[1][k])


def test_matches_a_loop_written_with_the_soma_functions_alone():
    """With nothing at the dendrites, the network is two layers of plain LIF somas."""
    spikes = poisson_spikes(torch.full((3, 50), 100.0), 100, DT, gen(4))
    net = small_net()
    h, o = soma.initial_soma_state(torch.zeros(3, 20)), soma.initial_soma_state(torch.zeros(3, 5))
    h_counts, o_counts = torch.zeros(3, 20), torch.zeros(3, 5)
    for t in range(100):
        h_events, h = soma.soma_step(soma.somatic_input(spikes[t], net.w_hidden, DT), h)
        o_events, o = soma.soma_step(soma.somatic_input(h_events, net.w_out, DT), o)
        h_counts, o_counts = h_counts + h_events, o_counts + o_events
    hidden_counts, out_counts = reference.run_inference(spikes, net)
    assert torch.equal(hidden_counts, h_counts) and torch.equal(out_counts, o_counts)
    assert out_counts.sum() > 0


# --- predict -----------------------------------------------------------------------------------------------------


def test_prediction_is_the_most_active_output_and_ties_go_to_the_lowest_index():
    counts = torch.tensor([[0.0, 3.0, 7.0, 1.0], [2.0, 5.0, 5.0, 0.0], [0.0, 0.0, 0.0, 0.0]])
    assert reference.predict(counts).tolist() == [2, 1, 0]


# --- run_training ------------------------------------------------------------------------------------------------

SMALL = reference.NetworkParameters(n_in=50, n_hidden=20, n_out=5, gain=0.03)


def small_cfg(model="signed", eta=1e-8, **learning) -> reference.RunConfig:
    return reference.RunConfig(
        network=SMALL, learning=reference.LearningParameters(model=model, eta=eta, **learning)
    )


def small_batch(batch=4, seed=1):
    spikes = poisson_spikes(torch.full((batch, 50), 100.0), 100, DT, gen(seed))
    labels = torch.arange(batch) % 5
    return spikes, labels


@pytest.mark.parametrize("model", ["signed", "unsigned"])
def test_training_changes_both_weight_matrices_without_touching_the_ones_passed_in(model):
    spikes, labels = small_batch()
    before = reference.init_weights(SMALL, gen())
    copies = [w.clone() for w in before]
    after, hidden_counts, out_counts = reference.run_training(
        spikes, labels, before, small_cfg(model), gen(2)
    )
    assert after.w_hidden.shape == (20, 50) and after.w_out.shape == (5, 20)
    assert not torch.equal(after.w_hidden, before.w_hidden)
    assert not torch.equal(after.w_out, before.w_out)
    assert torch.equal(before.w_hidden, copies[0]) and torch.equal(before.w_out, copies[1])
    assert hidden_counts.shape == (4, 20) and out_counts.shape == (4, 5)


@pytest.mark.parametrize("model", ["signed", "unsigned"])
def test_with_a_learning_rate_of_zero_it_is_the_forward_pass(model):
    """Feedback and teaching only label events as bursts. With no weight change, the events are run_inference's."""
    spikes, labels = small_batch()
    weights = reference.init_weights(SMALL, gen())
    after, hidden_counts, out_counts = reference.run_training(
        spikes, labels, weights, small_cfg(model, eta=0.0), gen(2)
    )
    assert torch.equal(after.w_hidden, weights.w_hidden) and torch.equal(after.w_out, weights.w_out)
    expected = reference.run_inference(spikes, weights)
    assert torch.equal(hidden_counts, expected[0]) and torch.equal(out_counts, expected[1])
    assert out_counts.sum() > 0


def test_same_seed_gives_the_same_training_result():
    spikes, labels = small_batch()
    weights = reference.init_weights(SMALL, gen())
    a = reference.run_training(spikes, labels, weights, small_cfg(), gen(5))
    b = reference.run_training(spikes, labels, weights, small_cfg(), gen(5))
    c = reference.run_training(spikes, labels, weights, small_cfg(), gen(6))
    assert torch.equal(a[0].w_out, b[0].w_out) and torch.equal(a[0].w_hidden, b[0].w_hidden)
    assert not torch.equal(a[0].w_out, c[0].w_out)


@pytest.mark.parametrize("model", ["signed", "unsigned"])
def test_sign_convention_an_output_below_its_target_gets_stronger_input_weights(model):
    """Replication notes §1. The correct class's output starts far below 200 Hz, so its incoming weights must
    grow. A wrong class's output firing far above 20 Hz must have its incoming weights shrink."""
    n = reference.NetworkParameters(n_in=50, n_hidden=20, n_out=2, gain=0.03)
    weights = reference.init_weights(n, gen())
    # Give both outputs the same positive weights from every hidden neuron, so both fire at about 60-130 Hz.
    weights = weights._replace(w_out=torch.full((2, 20), 6e-4))
    spikes = poisson_spikes(torch.full((16, 50), 100.0), 100, DT, gen(1))
    labels = torch.zeros(16, dtype=torch.long)  # class 0 is correct for every sample
    cfg = reference.RunConfig(network=n, learning=reference.LearningParameters(model=model))
    after, _, out_counts = reference.run_training(spikes, labels, weights, cfg, gen(2))
    rates = out_counts.mean(dim=0) / 0.1
    assert (
        20 < rates[0] < 200 and rates[1] > 20
    )  # the premise: output 0 below its target, output 1 above
    change = (after.w_out - weights.w_out).sum(dim=1)
    assert change[0] > 0  # correct class, below 200 Hz: strengthen
    assert change[1] < 0  # wrong class, above 20 Hz: weaken


def test_symmetric_feedback_is_the_scaled_transpose_of_the_output_weights():
    w_out = torch.randn(10, 100, generator=gen())
    learn = reference.LearningParameters()
    b = reference.feedback_weights(w_out, learn)
    assert b.shape == (100, 10)
    torch.testing.assert_close(
        b, 0.1 * w_out.T
    )  # the paper's scale: 10 outputs / 100 hidden neurons
    torch.testing.assert_close(
        reference.feedback_weights(w_out, learn._replace(feedback_scale=1.0)), w_out.T
    )


def test_without_feedback_the_hidden_weights_barely_move_in_the_signed_model():
    """In the signed model a hidden neuron only bursts if something reaches its dendrite. With the feedback
    scaled to zero, only the (tiny) regulariser is left, so w_hidden changes far less than with feedback."""
    spikes, labels = small_batch(batch=8)
    weights = reference.init_weights(SMALL, gen())
    moved = {}
    for scale in (0.0, 1.0):
        after, _, _ = reference.run_training(
            spikes, labels, weights, small_cfg(feedback_scale=scale), gen(2)
        )
        moved[scale] = (after.w_hidden - weights.w_hidden).abs().sum().item()
    assert moved[1.0] > 5 * moved[0.0]


def test_unknown_model_or_feedback_name_is_an_error():
    spikes, labels = small_batch()
    weights = reference.init_weights(SMALL, gen())
    with pytest.raises(ValueError, match="unknown model"):
        reference.run_training(spikes, labels, weights, small_cfg(model="sined"))
    with pytest.raises(ValueError, match="unknown feedback"):
        reference.run_training(spikes, labels, weights, small_cfg(feedback="fa"))


# --- with_setting ------------------------------------------------------------------------------------------------


def test_with_setting_changes_one_nested_setting_and_leaves_the_original_alone():
    cfg = reference.RunConfig()
    changed = reference.with_setting(cfg, "learning.eta", 3e-5)
    assert changed.learning.eta == 3e-5 and cfg.learning.eta == reference.LearningParameters().eta
    assert changed.network == cfg.network and changed.learning.model == cfg.learning.model
    assert reference.with_setting(cfg, "neuron.soma.tau_s", 0.02).neuron.soma.tau_s == 0.02
    assert reference.with_setting(cfg, "seed", 4).seed == 4


def test_with_setting_rejects_a_name_that_does_not_exist():
    with pytest.raises(AttributeError, match="no setting"):
        reference.with_setting(reference.RunConfig(), "learning.etta", 1e-5)


# --- feedback rule and presets -----------------------------------------------------------------------------------


def test_feedback_rule_chooses_which_way_the_layer_sizes_divide():
    w_out = torch.randn(10, 100, generator=gen())  # 100 lower-order neurons, 10 higher-order
    paper = reference.LearningParameters(feedback_rule="higher_over_lower")
    thesis = reference.LearningParameters(feedback_rule="lower_over_higher")
    torch.testing.assert_close(reference.feedback_weights(w_out, paper), 0.1 * w_out.T)
    torch.testing.assert_close(reference.feedback_weights(w_out, thesis), 10.0 * w_out.T)
    square = torch.randn(100, 100, generator=gen())
    for p in (paper, thesis):  # equal layers: no scaling either way
        torch.testing.assert_close(reference.feedback_weights(square, p), square.T)
    fixed = thesis._replace(feedback_scale=0.5)  # an explicit scale overrides the rule
    torch.testing.assert_close(reference.feedback_weights(w_out, fixed), 0.5 * w_out.T)
    with pytest.raises(ValueError, match="unknown feedback_rule"):
        reference.feedback_weights(w_out, paper._replace(feedback_rule="sideways"))


def test_default_feedback_rule_is_the_papers_so_older_results_are_unchanged():
    assert reference.LearningParameters().feedback_rule == "higher_over_lower"


def test_presets_hold_the_values_recorded_in_the_replication_notes():
    from burstlab import presets

    tuned, thesis = presets.preset("tuned"), presets.preset("thesis")
    assert (tuned.network.gain, tuned.learning.eta, tuned.encoder.normalization) == (
        0.02,
        1e-5,
        "mean_clip",
    )
    assert (tuned.teaching.gamma_t, tuned.teaching.gamma_r) == (1e-3, 1e-5)
    assert thesis.network.gain == 0.1
    assert (
        thesis.learning.feedback_rule == "lower_over_higher"
        and thesis.learning.feedback_scale is None
    )
    assert thesis.learning.eta == pytest.approx(1e-6)  # 1e-8 per image at batch 100
    assert (thesis.teaching.gamma_t, thesis.teaching.gamma_r) == (1e-2, 1e-4)
    assert (thesis.encoder.normalization, thesis.encoder.rate_min, thesis.encoder.rate_max) == (
        "mean",
        0.0,
        200.0,
    )
    assert thesis.encoder.target_mean == pytest.approx(100 / 784)
    assert thesis.protocol.batch_size == tuned.protocol.batch_size == 100
    json.dumps(reference.config_dict(thesis))  # still a saveable record
    with pytest.raises(ValueError, match="unknown preset"):
        presets.preset("guess")


def test_best_setting_presets():
    from burstlab import presets

    deep = presets.preset("signed_deep")
    assert (deep.learning.model, deep.network.gain, deep.teaching.rate_hidden) == (
        "signed",
        0.04,
        80.0,
    )
    assert (deep.learning.feedback_scale, deep.learning.feedback_scale_hidden) == (1.0, 0.3)
    assert (deep.teaching.gamma_t, deep.learning.eta) == (3e-3, 3e-6)
    unsigned = presets.preset("unsigned_thesis")
    assert (unsigned.learning.model, unsigned.learning.unsigned_feedback) == (
        "unsigned",
        "bursts_minus_baseline",
    )
    assert unsigned.network == presets.preset("thesis").network
