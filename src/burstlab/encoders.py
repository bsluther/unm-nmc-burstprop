"""Input encoding: turning images into spike trains (Stuck et al. 2025, §3.8).

AI DISCLOSURE: this file was written by Claude Opus, from a design discussion with Brian Luther. Encoders are
infrastructure (architecture §5), so unlike soma.py or bursts.py the function bodies here are Claude's too.

The input layer has no neurons to simulate. Each pixel is a spike source: it fires at random, at a rate set by
the pixel's brightness. Encoding is two steps:

    1. pixels -> rates   each pixel gets a firing rate in Hz (20 Hz for black up to 200 Hz for white)
    2. rates  -> spikes  each timestep, each pixel fires with probability rate * dt

The result of step 2 is an event train, the same kind of 0/1 tensor that soma.soma_step emits. From the hidden
layer's point of view, input pixels and neurons look the same: both arrive through soma.somatic_input.
"""

from typing import NamedTuple

import torch
from torch import Tensor


# --- Parameters ------------------------------------------------------------------------------------------------
class EncoderParameters(NamedTuple):
    """Settings of the input encoding. Save them with a run (`._asdict()`) to record how its inputs were made.

    normalization:  how each image's brightness is adjusted before the mapping to rates. One of:
                      "none"       use the pixels as they are.
                      "mean_clip"  scale each image so its mean pixel intensity is target_mean, then cap pixels
                                   at 1. Our reading of §3.8 (replication notes §6).
                      "mean"       scale each image so its mean pixel intensity is target_mean, with no cap.
                                   What the thesis code does (replication notes §9): pixels can exceed 1, so
                                   rates can exceed rate_max.
                    New cases get a new name, so old run configs keep their meaning.
    target_mean:    the mean intensity every image is scaled to. Used by "mean_clip" and "mean". The default
                    is the mean over the MNIST training set, so a typical image is unchanged. Other datasets
                    need their own value. The thesis code uses 100 / 784 (pixels summing to 100).
    rate_min:       firing rate of a pixel of intensity 0, Hz (paper: 20; thesis code: 0, so black is silent).
    rate_max:       firing rate of a pixel of intensity 1, Hz (paper: 200).
    """

    normalization: str = "mean_clip"
    target_mean: float = 0.1307
    rate_min: float = 20.0
    rate_max: float = 200.0


DEFAULT_ENCODER_PARAMETERS = EncoderParameters()


# --- Step 1: pixels -> rates -----------------------------------------------------------------------------------
def normalize_images(images: Tensor, normalization: str, target_mean: float) -> Tensor:
    """Adjust each image's overall brightness. See EncoderParameters.normalization for the cases.

    images: (batch, n_pixels), intensities in 0..1. Returns the same shape, still in 0..1 except for "mean",
    which can exceed 1.

    Why normalize at all: images differ a lot in how much "ink" they have. An MNIST "1" has about half the mean
    intensity of a "0". Without normalizing, a bright image drives the hidden layer harder than a dim one for
    reasons unrelated to which digit it is.

    Why clip: scaling a dim image up to target_mean pushes its brightest pixels past 1 (in about half of MNIST),
    which would mean rates above rate_max. Capping at 1 keeps the paper's 20-200 Hz range, at the cost that the
    dimmest images end up somewhat below target_mean.
    """
    if normalization == "none":
        return images
    if normalization in ("mean_clip", "mean"):
        # The clamp keeps an all-black image all black, instead of dividing by zero.
        mean = images.mean(dim=-1, keepdim=True).clamp(min=1e-8)
        scaled = images * (target_mean / mean)
        return scaled.clamp(max=1.0) if normalization == "mean_clip" else scaled
    raise ValueError(
        f"unknown normalization {normalization!r}: expected 'none', 'mean_clip' or 'mean'"
    )


def pixels_to_rates(images: Tensor, p: EncoderParameters = DEFAULT_ENCODER_PARAMETERS) -> Tensor:
    """Firing rate in Hz for every pixel: normalize the image, then map intensity 0..1 linearly onto
    rate_min..rate_max (§3.8).

    images: (batch, n_pixels), intensities in 0..1. Returns (batch, n_pixels) rates in Hz.

    A black pixel still fires at rate_min (20 Hz), so every input unit is always somewhat active. The digit is
    carried by which pixels fire faster than that floor.
    """
    x = normalize_images(images, p.normalization, p.target_mean)
    return p.rate_min + (p.rate_max - p.rate_min) * x


# --- Step 2: rates -> spikes -----------------------------------------------------------------------------------
def poisson_spikes(
    rates_hz: Tensor,  # (batch, n) firing rates in Hz
    n_steps: int,
    dt: float,
    generator: torch.Generator | None = None,
) -> Tensor:
    """Random spike trains with the given firing rates, for a whole sample at once.

    Returns a 0/1 tensor of shape (n_steps, *rates_hz.shape), time first. spikes[t] is the event train for
    timestep t, shaped like rates_hz.

    In each timestep of length dt, a source with rate r fires with probability r * dt, independently of every
    other step and source. At 200 Hz and dt = 1 ms that's 0.2 per step, so 100 steps (the paper's 100 ms sample)
    gives about 20 spikes. At 20 Hz it's about 2.

    This is called a Poisson spike train because, for small r * dt, the number of spikes in a window follows a
    Poisson distribution. At most one spike fits in a step, so rates above 1/dt (1000 Hz) can't be represented.

    Pass a seeded `generator` for reproducible spikes. Same as Norse's poisson_encode(rates_hz, n_steps,
    f_max=1.0, dt=dt), which the tests use as a cross-check (docs/norse/gotchas.md G10).
    """
    u = torch.rand(n_steps, *rates_hz.shape, generator=generator, device=rates_hz.device)
    return (u < rates_hz * dt).to(rates_hz.dtype)
