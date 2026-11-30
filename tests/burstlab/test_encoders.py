"""Tests defining the input encoders (burstlab/encoders.py). AI DISCLOSURE: written by Claude Opus."""

import norse.torch as snn
import pytest
import torch

from burstlab.encoders import EncoderParameters, normalize_images, pixels_to_rates, poisson_spikes

DT = 1e-3


def gen(seed: int = 0) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


# --- poisson_spikes ----------------------------------------------------------------------------------------------


def test_spikes_are_zero_or_one_with_time_as_the_first_dimension():
    rates = torch.full((4, 784), 100.0)
    spikes = poisson_spikes(rates, 100, DT, gen())
    assert spikes.shape == (100, 4, 784)
    assert spikes.dtype == rates.dtype
    assert ((spikes == 0) | (spikes == 1)).all()


def test_measured_rate_matches_the_requested_rate_in_hz():
    """The paper's two extremes: 20 Hz (black pixel) and 200 Hz (white pixel)."""
    rates = torch.tensor([20.0, 200.0]).repeat(2000, 1)  # 2000 sources at each rate
    spikes = poisson_spikes(rates, 1000, DT, gen())  # 1 s of simulated time
    measured = spikes.mean(dim=(0, 1)) / DT  # spikes per second
    torch.testing.assert_close(measured, torch.tensor([20.0, 200.0]), rtol=0.02, atol=0)


def test_a_100_ms_sample_has_about_2_spikes_at_20_hz_and_20_at_200_hz():
    rates = torch.tensor([20.0, 200.0]).repeat(5000, 1)
    counts = poisson_spikes(rates, 100, DT, gen()).sum(dim=0)  # spikes per source over the sample
    torch.testing.assert_close(counts.mean(dim=0), torch.tensor([2.0, 20.0]), rtol=0.03, atol=0)


def test_zero_rate_never_fires_and_a_rate_of_one_over_dt_always_fires():
    rates = torch.tensor(
        [[0.0, 1 / DT, 5 / DT]]
    )  # above 1/dt saturates: at most one spike per step
    spikes = poisson_spikes(rates, 200, DT, gen())
    assert (spikes[:, 0, 0] == 0).all()
    assert (spikes[:, 0, 1:] == 1).all()


def test_same_seed_gives_the_same_spikes_and_a_different_seed_does_not():
    rates = torch.full((2, 50), 100.0)
    a = poisson_spikes(rates, 100, DT, gen(1))
    assert torch.equal(a, poisson_spikes(rates, 100, DT, gen(1)))
    assert not torch.equal(a, poisson_spikes(rates, 100, DT, gen(2)))


def test_matches_norse_poisson_encode_with_rates_in_hz():
    """Cross-check: same seed, same spikes. f_max=1.0 makes Norse read its input as Hz (gotchas G10)."""
    rates = 20 + 180 * torch.rand(3, 784, generator=gen(5))
    ours = poisson_spikes(rates, 100, DT, gen(7))
    theirs = snn.poisson_encode(rates, 100, f_max=1.0, dt=DT, generator=gen(7))
    assert torch.equal(ours, theirs)


# --- pixels_to_rates ---------------------------------------------------------------------------------------------

NO_NORM = EncoderParameters(normalization="none")


def test_defaults_are_the_papers_rates_with_mean_clip_normalization():
    p = EncoderParameters()
    assert (p.normalization, p.rate_min, p.rate_max) == ("mean_clip", 20.0, 200.0)
    assert set(p._asdict()) == {
        "normalization",
        "target_mean",
        "rate_min",
        "rate_max",
    }  # what a run records


def test_without_normalization_black_is_20_hz_white_is_200_hz_and_the_map_is_linear():
    images = torch.tensor([[0.0, 0.5, 1.0]])
    torch.testing.assert_close(
        pixels_to_rates(images, NO_NORM), torch.tensor([[20.0, 110.0, 200.0]])
    )


def test_mean_clip_leaves_an_image_already_at_the_target_mean_unchanged():
    images = torch.tensor([[0.0, 0.2, 0.4, 0.2]])  # mean 0.2
    torch.testing.assert_close(normalize_images(images, "mean_clip", 0.2), images)


def test_mean_clip_dims_a_bright_image_to_exactly_the_target_mean():
    images = torch.tensor([[0.0, 0.8, 1.0, 0.6]])  # mean 0.6
    out = normalize_images(images, "mean_clip", 0.15)
    torch.testing.assert_close(out, images / 4)
    torch.testing.assert_close(out.mean(), torch.tensor(0.15))


def test_mean_clip_brightens_a_dim_image_but_caps_pixels_at_one():
    images = torch.tensor([[0.0, 0.0, 0.1, 0.5]])  # mean 0.15, scaled by 2 -> [0, 0, 0.2, 1.0]
    out = normalize_images(images, "mean_clip", 0.3)
    torch.testing.assert_close(out, torch.tensor([[0.0, 0.0, 0.2, 1.0]]))
    images = torch.tensor([[0.0, 0.0, 0.0, 0.4]])  # mean 0.1, scaled by 3 -> 1.2, capped at 1
    out = normalize_images(images, "mean_clip", 0.3)
    torch.testing.assert_close(out, torch.tensor([[0.0, 0.0, 0.0, 1.0]]))
    assert out.mean() < 0.3  # the cost of clipping: this image ends up below the target


def test_each_image_in_a_batch_is_normalized_on_its_own():
    images = torch.tensor([[0.0, 0.2, 0.4, 0.2], [0.0, 0.4, 0.8, 0.4]])  # means 0.2 and 0.4
    out = normalize_images(images, "mean_clip", 0.2)
    torch.testing.assert_close(out[0], out[1])


def test_rates_stay_within_20_to_200_hz_for_any_image():
    images = (
        torch.rand(64, 784, generator=gen(3)) ** 4
    )  # mostly dark, a few bright pixels, like a digit
    for p in (EncoderParameters(), NO_NORM):
        rates = pixels_to_rates(images, p)
        assert rates.min() >= 20.0 and rates.max() <= 200.0


def test_an_all_black_image_is_20_hz_everywhere():
    rates = pixels_to_rates(torch.zeros(1, 784))
    torch.testing.assert_close(rates, torch.full((1, 784), 20.0))


def test_an_unknown_normalization_name_is_an_error():
    with pytest.raises(ValueError, match="unknown normalization"):
        pixels_to_rates(torch.zeros(1, 4), EncoderParameters(normalization="meen_clip"))


def test_mean_normalization_reaches_the_target_mean_exactly_and_does_not_clip():
    images = torch.tensor(
        [[0.0, 0.0, 0.0, 0.4]]
    )  # mean 0.1, scaled by 3 -> 1.2: above 1, left alone
    out = normalize_images(images, "mean", 0.3)
    torch.testing.assert_close(out, torch.tensor([[0.0, 0.0, 0.0, 1.2]]))
    torch.testing.assert_close(out.mean(), torch.tensor(0.3))


def test_thesis_style_encoding_is_200_hz_times_intensity_with_pixels_summing_to_100():
    """Replication notes §9: no 20 Hz floor, so black pixels are silent, and rates can exceed 200 Hz."""
    p = EncoderParameters(normalization="mean", target_mean=100 / 784, rate_min=0.0)
    images = torch.rand(8, 784, generator=gen(3)) ** 6
    rates = pixels_to_rates(images, p)
    torch.testing.assert_close(rates.sum(dim=1), torch.full((8,), 200.0 * 100), rtol=1e-4, atol=0)
    assert pixels_to_rates(torch.zeros(1, 784), p).sum() == 0
    thin = torch.zeros(1, 784)
    thin[0, :50] = 1.0  # 50 white pixels: scaled by 2 to sum to 100, so they fire at 400 Hz
    torch.testing.assert_close(pixels_to_rates(thin, p)[0, :50], torch.full((50,), 400.0))
