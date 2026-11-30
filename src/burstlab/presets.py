"""Named sets of settings: whole configurations that are meant to be used together.

AI DISCLOSURE: this file was written by Claude Opus, from a design discussion with Brian Luther.

Stuck et al. 2025 leaves several scales unstated, and the code printed in Stuck's MSc thesis differs from the
paper's text in others (replication notes §9). Those settings interact, so changing one alone can land in a
regime neither source describes. A preset names one coherent choice for all of them. A run records the full
RunConfig it used, so a preset's name never has to be trusted later.

    "tuned"   Our own choices, found by sweeps before the thesis code turned up (replication notes §5-7): small
              initial weights that start the network near the paper's target rates, the paper's 20-200 Hz
              input, and the paper's values for the teaching and regularising strengths.
    "thesis"  The thesis code's conventions, converted to our units: weights five times larger, feedback scaled
              by lower / higher layer size, teaching and regularising signals ten times stronger, a learning
              rate ten times smaller, and input rates of 200 Hz x intensity with no floor.

    "signed_deep"      `tuned`, adjusted so the signed model trains at every depth we have tried.
    "unsigned_thesis"  `thesis`, with the unsigned model and the thesis code's baseline-subtracted feedback.

All use batches of 100 (architecture §4), which neither source does: they present one image at a time.
"""

from burstlab import reference
from burstlab.encoders import EncoderParameters
from burstlab.layered import LayeredNetworkParameters
from burstlab.teachingSig_hiddenTR import TeachingParameters

BATCH = 100


def tuned() -> reference.RunConfig:
    """Our choices. eta = 1e-5 at batch 100 is 1e-7 per image."""
    return reference.RunConfig(
        network=LayeredNetworkParameters(gain=0.02),
        learning=reference.LearningParameters(eta=1e-5),
        protocol=reference.ProtocolParameters(batch_size=BATCH),
    )


def thesis() -> reference.RunConfig:
    """The thesis code's conventions in our units (replication notes §9 has the listing's line numbers).

    How each value follows. In the thesis code a spike of weight w moves the somatic potential by w. In ours it
    moves it by w / tau_s (soma.somatic_input), so our weights are tau_s = 0.01 times theirs.
      - gain: their standard deviation is 10 / sqrt(n_pre), so ours is 0.1 / sqrt(n_pre).
      - feedback: theirs is the forward weights times lower / higher layer size. The same factor applies to ours.
      - gamma_t, gamma_r: their code adds T and R to the dendrite every step without the dt / tau factor of
        eq. 5, so the dendritic potential settles at tau_d / dt = 10 times the signal. Ours follows eq. 5, so
        the same potential needs 10 times the strength: 1e-2 and 1e-4.
      - eta: theirs is 1e-4 on a trace that jumps by 1 per event. Our trace is in Hz (1 / tau times theirs) and
        our weights are tau times theirs, giving 1e-4 * tau^2 = 1e-8 per image, so 1e-6 at batch 100.
      - input: pixels scaled to sum to 100 (mean 100 / 784), no clipping, rate = 200 Hz x intensity, no floor.
    """
    return reference.RunConfig(
        encoder=EncoderParameters(normalization="mean", target_mean=100 / 784, rate_min=0.0),
        network=LayeredNetworkParameters(gain=0.1),
        learning=reference.LearningParameters(eta=1e-8 * BATCH, feedback_rule="lower_over_higher"),
        teaching=TeachingParameters(gamma_t=1e-2, gamma_r=1e-4),
        protocol=reference.ProtocolParameters(batch_size=BATCH),
    )


def signed_deep() -> reference.RunConfig:
    """Our best setting for the signed model at every depth so far (replication notes §10).

    `tuned`, changed so that deep networks stay active: larger initial weights (gain 0.04), a hidden target of
    80 Hz (the regulariser sets the rate while a neuron is active, so the mean ends up well below the target),
    feedback at full strength into the top hidden layer but damped to 0.3 between hidden layers (bursts
    multiply on the way down), a teaching signal three times the paper's, and a learning rate of 3e-6. At
    `tuned`'s 1e-5 a two-layer network peaks near epoch 8 and then declines over a 100-epoch run.
    """
    base = tuned()
    return base._replace(
        network=base.network._replace(gain=0.04),
        learning=base.learning._replace(eta=3e-6, feedback_scale=1.0, feedback_scale_hidden=0.3),
        teaching=base.teaching._replace(gamma_t=3e-3, rate_hidden=80.0),
    )


def unsigned_thesis() -> reference.RunConfig:
    """Our best setting for the unsigned model so far (replication notes §10): the thesis conventions, with the
    thesis code's baseline-subtracted feedback. Under `tuned` the unsigned model does not learn."""
    base = thesis()
    return base._replace(
        learning=base.learning._replace(model="unsigned", unsigned_feedback="bursts_minus_baseline")
    )


PRESETS = {
    "tuned": tuned,
    "thesis": thesis,
    "signed_deep": signed_deep,
    "unsigned_thesis": unsigned_thesis,
}


def preset(name: str) -> reference.RunConfig:
    """The RunConfig of a named preset. Change individual settings afterwards with reference.with_setting."""
    if name not in PRESETS:
        raise ValueError(f"unknown preset {name!r}: expected one of {sorted(PRESETS)}")
    return PRESETS[name]()
