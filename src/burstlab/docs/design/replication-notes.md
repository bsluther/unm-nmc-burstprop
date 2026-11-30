AI DISCLOSURE: this file was drafted by Claude Opus from a reading of Stuck et al. 2025 and Payeur et al. 2021.

# Stuck 2025 replication notes

These are working notes on where `docs/papers/stuck2025.pdf` (repo root) is ambiguous, inconsistent, or likely to
cause trouble. Each item is tagged:

- **[paper]**: stated in the paper, with a section or equation reference. Check against the PDF before relying on
  it.
- **[derived]**: our own reasoning from the paper's equations. The paper doesn't state it.
- **[hypothesis]**: an untested claim. It needs a test or measurement before anyone treats it as true.

If an item turns out to be wrong, fix or delete it. Don't leave stale claims here.

## Targets [paper]

From S-§4.1–4.2 (10 initializations each, $\pm$ is the standard error of the mean). Burstprop was trained for 100
epochs, BPTT for 200.

| Network | Signed | Unsigned | BPTT |
|---|---|---|---|
| 1 hidden $\times$ 100, symmetric feedback | $97.2 \pm 0.1\%$ | $96.8 \pm 0.1\%$ | $97.7 \pm 0.1\%$ |
| 4 hidden $\times$ 100, symmetric feedback | $95.9 \pm 0.1\%$ | $64 \pm 1\%$ | $84 \pm 1\%$ |
| 4 hidden $\times$ 100, FA | $95.6 \pm 0.1\%$ | $85 \pm 1\%$ | n/a |

## 1. The sign conventions conflict

- **[paper]** Eq. 9: the teaching signal is
  $T_i = \gamma_T \, \partial \varepsilon_T / \partial \bar{E} = -2\gamma_T (\hat{E}_i - \bar{E}_i)$. So the output
  dendrite carries $+\partial L / \partial \bar{E}$.
- **[paper]** Eq. 13 (signed): $dw_{ij}/dt = -\eta \, \tilde{E}_j (B^+_i - B^-_i)$. Eq. 14 (unsigned):
  $dw_{ij}/dt = -\eta \, \tilde{E}_j (B_i - B_P S_i)$.
- **[paper]** The prose under eq. 14 says: for the unsigned model, negative weight changes happen on postsynaptic
  spikes and positive changes on postsynaptic bursts. That's the opposite of eq. 14 as written, and matches
  Payeur's convention (P-eq. 1, no leading minus).
- **[paper]** Fig. 2F shows positive weight changes while $\tilde{V}_d > 0$ (Fig. 2A) and negative ones while
  $\tilde{V}_d < 0$, in both models.
- **[derived]** So Fig. 2 was made with bursts potentiating: consistent with the prose and with our decision below,
  not with eqs. 13–14 as printed.
- **[derived]** Eqs. 9, 13, and 14 are consistent with each other and implement gradient descent. If a rate is below
  target, $T < 0$, so $\tilde{V}_d < 0$, which gives negative bursts (signed) or fewer bursts (unsigned), and the
  weights grow. Only the product of signs along the chain matters.
- **Decision:** we use Payeur's convention (bursts potentiate). $T$, $R$, and the rule each carry the opposite sign
  from Stuck's printed eqs. 9, 10, 13, and 14 (architecture §12). A test pins it: *a positive burst with a positive
  presynaptic trace strengthens the synapse*, and later, *an output rate below target $\Rightarrow$ its incoming
  weights grow*.

## 2. The unsigned model leaks a baseline into hidden dendrites

- **[paper]** The unsigned burst probability is $\sigma(\tilde{V}_d)$, which is 0.5 at $\tilde{V}_d = 0$ (§3.1.4,
  §3.5). Hidden dendritic input is $I_{FB} + R_i$, with $I_{FB} = \sum_j b_{ij} \hat{B}_j$ (eqs. 7, 12). There's no
  baseline subtraction at the dendrite. The plasticity rule subtracts $B_P = 0.5$ (eq. 14), but the dendritic input
  does not.
- **[derived]** With zero output error, output neurons still burst at $p = 0.5$. So hidden dendrites receive about
  $\sum_j b_{ij} \cdot 0.5 \cdot e_j \neq 0$, a signal that depends only on forward activity. The signed model emits
  no bursts at zero error. Payeur's rate code subtracts the no-teacher burst rate explicitly
  (`~/dev/clones/Burstprop/layers.py`, `delta = -(self.b_t - self.b)`).
- **[hypothesis]** This bias contributes to the unsigned model's drop in accuracy with depth (64% at 4 layers).
  Test it by measuring the hidden-layer $\Delta W$ against the true gradient, with and without a dendritic baseline
  subtraction.

- **Measured (100 images, batch 10, $\eta = 10^{-6}$, gain 0.02; ablations on `experiments/memorize.py`):** the
  unsigned model's failure to memorize is not caused by this baseline. It fails the same way with the feedback
  scaled to zero. It also fails with no teacher, no regulariser and no feedback at all: the rule alone silences
  every output within 50 epochs, while the signed rule under the same conditions changes nothing. The cause is
  the rule's sampling noise (next item).
- **[derived]** The unsigned rule changes a weight on *every* postsynaptic event, by $\pm 0.5\,\eta\,\tilde{E}_j$,
  even at zero error. Only the small imbalance $P_B - 0.5$ carries signal. So the weights do a random walk, and
  a neuron whose weights wander to where it stops firing stops updating and stays silent. To move the weights a
  given distance over $N$ events, the noise-to-signal ratio is about $0.5 / ((P_B - 0.5)\sqrt{N})$: it shrinks
  only with more events at a smaller $\eta$. Batch size doesn't change it.
- **Measured:** with each burst replaced by its probability (no sampling), the unsigned model stays alive and
  learns: 56% and 55% on two seeds after 300 epochs, against 93% and 99% for the signed model. Slower learning is
  expected: near zero, $\sigma(\tilde{V}_d) - 0.5 \approx \tilde{V}_d / 4$ where $\tanh(\tilde{V}_d) \approx \tilde{V}_d$.
- **[hypothesis]** The unsigned model works in the paper's regime (small $\eta$, 6 million presentations) and
  fails in ours because we use a larger $\eta$ over far fewer presentations. Untested.

## 3. Noisy per-example error signal

- **[paper]** The hidden target rate is 20 Hz (eq. 10). Samples last 100 ms (§3.8).
- **[derived]** At about 20 Hz, a hidden neuron fires about 2 events per sample. That's about 2 Bernoulli draws of
  its burst label per example, and fewer still for the signed model, since $\tanh(|\tilde{V}_d|)$ is small for small
  errors. Actual rates during training are unknown until measured.
- **Action:** diagnostics should compare the spiking $\Delta W$ with its expected value and with the true gradient.

## 4. No temporal credit assignment

- **[paper]** §4.3: the authors don't expect temporal tasks to suit the algorithm, since those typically need BPTT.
  Eligibility traces use $\tau = 10$ ms (§3.1.3).
- Relevant to future temporal tasks (IMU). This is a research question, not something to fix in the replication.

## 5. Discretization is unspecified

- **[paper]** Eq. 6 writes $I_s = \sum_j w_{ij} S_j(t)$ with Dirac spike trains. §3.9 specifies forward Euler at
  $dt = 1$ ms but not how a Dirac spike maps to a per-step voltage change. Also marked "open" in
  `docs/norse/stuck2025-api-map.md`.
- **[paper]** The plasticity rules are written as $dw/dt$ (eqs. 13–14) with $\eta = 10^{-4}$. Whether $\eta$ is
  applied per step or multiplied by $dt$ is not stated.
- **Decision (traces):** a spike counts as a pulse of height $1/dt$, so traces ($\tilde{E}$, $\bar{E}$) are in Hz
  and a steady $r$ Hz neuron's trace averages $r$ (`traces.trace_step`). This matches the paper's targets in Hz
  (§3.4). The $\eta$ question is still open; Fig. 2 bears on it (next items).
- **[paper]** Fig. 2E: the eligibility trace jumps by about 1 per presynaptic event (peaks $\approx$ 1–2.5 for
  $\sim$50 Hz input) and decays with $\tau \approx 10$ ms. Fig. 2F: individual weight changes are
  $\approx (2\text{–}9) \times 10^{-5}$.
- **[derived]** That fits a trace that jumps by 1 per event (our Hz trace $\times\,\tau$) and an update applied once
  per event: $\Delta w \approx \eta \times \text{trace} \times \text{(burst term)}$
  $\approx 10^{-4} \times 1 \times 0.5 = 5 \times 10^{-5}$. Multiplying by $dt$ as well would give $\sim 10^{-8}$.
  With our Hz trace, the same updates need $\eta \approx 10^{-4} \times \tau = 10^{-6}$.
- **[hypothesis]** The MNIST experiments use the same trace scale and $\eta$ convention as Fig. 2. Check against
  training stability once the network runs; the figure may have been made separately.
- **[derived]** In our units the Fig. 2 reading gives $\eta \approx 10^{-4} \tau^2 = 10^{-8}$: one factor of
  $\tau$ because our trace is in Hz, and one because our weights are $\tau_s$ times the paper's (a spike of
  weight $w$ moves $\tilde{V}_s$ by $w/\tau_s$). This is the default in `reference.LearningParameters`.
- **Measured (`experiments/memorize.py`, 100 images, batch 10, gain 0.02):** the signed model memorizes at
  $\eta = 10^{-6}$ (93% and 99% on two seeds after 300 epochs). At $10^{-8}$ nothing visible happens in
  30,000 presentations, and at $10^{-5}$ the hidden layer goes silent. The paper's protocol has 200 times more
  presentations (6 million), so this doesn't show $10^{-8}$ is wrong for full training. Batch averaging also
  divides each sample's effect by the batch size. The unsigned model does not memorize at $10^{-6}$ (the whole
  network goes silent) or $10^{-7}$ (stays near chance).
- **Measured (batch size):** batch 100 at $\eta = 10^{-5}$ learns the same curve as batch 10 at $\eta = 10^{-6}$
  (89.8% against 89.1% test accuracy after 5 epochs), about five times faster on one CPU thread. The learning
  per image is $\eta / \text{batch size}$, here $10^{-7}$. This is the default protocol
  (`reference.ProtocolParameters`).
- **Impact:** both choices set the scale at which weights, initialization, $\gamma_T$, $\gamma_R$, and $\eta$
  compare with the paper. Record each choice where it's made.

## 6. Other specification gaps [paper]

- **Weight init (§3.7):** the text says "standard deviation proportional to the square root of the number of
  presynaptic neurons". Taken literally that's $\propto \sqrt{n}$. The cited convention is probably
  $\propto 1/\sqrt{n}$. Feedback weights are scaled by (number of higher-order neurons / number of lower-order
  neurons). FA/DFA matrices must start within $90^\circ$ of the forward weights.
  - **Decision:** forward weights are $\mathcal{N}(0, g/\sqrt{n_{\text{pre}}})$ with gain $g = 0.02$
    (`reference.NetworkParameters`). The paper gives no constant. With our somatic input convention (one spike of
    weight $w$ moves $\tilde{V}_s$ by $w/\tau_s$), $g = 0.02$ makes the untrained network fire at about 46 Hz
    (hidden) and 39 Hz (output), near the paper's 20–200 Hz targets. $g = 0.01$ leaves the outputs almost silent
    and $g = 0.05$ drives them past 150 Hz (`experiments/init_rates.py`).
  - **[derived]** Many neurons are silent for a whole sample at any gain (30% of hidden neuron-samples at
    $g = 0.02$): the weights are zero-mean and every input fires at $\geq 20$ Hz, so about half the neurons get
    net negative drive. A silent neuron can't burst, so it can't learn. Watch this once plasticity is on.
- **Input normalization (§3.8):** each image is normalized to a constant average intensity, but the constant isn't
  given. Pixels "ranging from 0 to 1" are then mapped linearly to 20–200 Hz Poisson rates.
  - **[derived]** The two statements can't both hold literally. MNIST training images have mean intensity $0.131$
    ($0.065$ at the 5th percentile, $0.207$ at the 95th; a "1" averages $0.076$, a "0" $0.173$). Scaling every
    image to the dataset mean pushes a pixel above 1 in 53% of images.
  - **Decision:** `encoders.EncoderParameters(normalization="mean_clip", target_mean=0.1307)`: scale each image
    to the MNIST training mean, then cap pixels at 1. The per-image mean rate is then $35$–$43.5$ Hz per pixel
    (5th percentile to maximum), against $32$–$57$ Hz (5th to 95th percentile) with `normalization="none"`.
    Whether the authors clipped is unknown.
- **Rate units (§3.4):** targets are in Hz (200 / 20). $\gamma_T = 10^{-3}$ and $\gamma_R = 10^{-5}$ only make
  sense once the units of the rate estimate $\bar{E}$ are fixed (see `docs/norse/gotchas.md` G11).
- **Notation:** eq. 4 defines the eligibility trace as $\bar{E}_j$, but eqs. 13–14 write $\tilde{E}_j$. §3.4.1 says
  the rate estimate for the teaching signal uses the same filter. Treat them as the same quantity unless the paper
  says otherwise.
- **Signed-model dendritic reset (§3.1.4):** resets "to the baseline", presumably $\tilde{V}_d = 0$.
- **Biases:** not mentioned. Assume none.
- **Testing (§3.9.2):** no dendritic input, plasticity off, and the prediction is the output neuron with the most
  activity over the sample.
- **BPTT baseline (§3.10):** a "sigmoid" surrogate and lr $2 \times 10^{-4}$. The optimizer and loss aren't
  specified. Norse's `"super"` surrogate is a fast sigmoid, not a logistic sigmoid (`docs/norse/gotchas.md` G13).

## 7. Error-signal strength: the paper's values are too weak in our setup

Signed model, 784-100-10, batch 100, $\eta = 10^{-5}$, gain 0.02, test accuracy after 10 epochs, mean of 2 seeds
(`runs/sweeps/plateau1`, `plateau2`; made with `experiments/sweep.py`).

- **[paper]** $\gamma_T = 10^{-3}$ was chosen as "strong enough ... while avoiding error signal saturation"
  (§3.4.1), and feedback weights are scaled by (higher-order neurons / lower-order neurons) $= 0.1$ "to ensure
  error signals do not saturate" (§3.7).
- **Measured:** with those values we reach 91.1% at 10 epochs and 92.6% at 30, with the hidden layer at about
  10 Hz and 75% of hidden neurons silent on a given sample. Accuracy rises with either signal:

  | Feedback scale | $\gamma_T$ | Test accuracy | Hidden rate |
  |---|---|---|---|
  | 0.03 | $10^{-3}$ | 85.5% | 6 Hz |
  | 0.1 (paper) | $3 \times 10^{-4}$ | 83.9% | 6 Hz |
  | 0.1 (paper) | $10^{-3}$ (paper) | 91.1% | 10 Hz |
  | 0.3 | $10^{-3}$ | 93.1% | 14 Hz |
  | 0.1 | $3 \times 10^{-3}$ | 93.5% | 15 Hz |
  | 1.0 | $10^{-3}$ | 94.8% | 25 Hz |
  | 3.0 | $10^{-3}$ | 95.1% | 40 Hz |
  | 1.0 | $3 \times 10^{-3}$ | 95.3% | 35 Hz |
  | 10.0 | $10^{-3}$ | 94.8% | 66 Hz |

- **Measured:** too strong is unstable. With (feedback scale) $\times\ \gamma_T \geq 9 \times 10^{-3}$ accuracy
  peaks and then collapses within 10 epochs (final 20–75%).
- **Measured:** a stronger regulariser hurts: $\gamma_R = 10^{-4}$ gives 85.8%, $10^{-3}$ gives 20%. Gain
  (0.015–0.03) and input normalization (`mean_clip` against `none`) move accuracy by under a point.
  $\eta = 3 \times 10^{-5}$ is worse (86%); $3 \times 10^{-6}$ is slightly behind at 10 epochs.
- **Measured (100 epochs, 5 seeds, feedback scale 1.0; `runs/sweeps/signed100`):** the paper reports
  $97.2 \pm 0.1\%$ for the signed model on this network.

  | $\gamma_T$ | Final test accuracy | Best epoch's test accuracy |
  |---|---|---|
  | $10^{-3}$ | $96.1 \pm 0.1\%$ | $96.4 \pm 0.0\%$ |
  | $3 \times 10^{-3}$ | $96.3 \pm 0.1\%$ | $96.6 \pm 0.1\%$ |

  ($\pm$ is the standard error of the mean.) Accuracy was 94.8% / 95.3% at 10 epochs and 95.6% / 96.0% at 30, so
  most of the gain comes early. The hidden layer ends at about 30 Hz / 50 Hz with 48% / 40% of hidden neurons
  silent on a given sample.
- **[hypothesis]** Our error signals are far from saturation where the paper's were near it, so some difference
  in scale between our setup and theirs remains unidentified (candidates: weight scale, the Dirac-spike
  convention of §5, batch averaging).

## 8. Deep networks go silent during training

Signed model, 4 hidden layers of 100 (`layered.py`), batch 100. Short single-seed runs (8,000–16,000 images), so
these are observations to follow up, not measurements.

- **[paper]** The signed model reaches $95.9 \pm 0.1\%$ with 4 hidden layers (§4.1).
- **Measured:** an untrained 4-layer network is healthy at gain 0.02: every layer fires at 35–50 Hz. After 2,000
  training images the layer rates are about 13, 8, 4, 2 and 1 Hz (bottom to top), and accuracy stays at chance.
- **Measured:** the first layer's weights drift down in the mean (by about 0.04 of their initial standard
  deviation) within the first 2,000 images. Every input fires at $\geq 20$ Hz, so a small mean shift moves
  $\tilde{V}_s$ a lot. The one-hidden-layer network shows the same drift (hidden rate 49 Hz to 22 Hz) and
  survives it. In the deep network the weights of the upper layers barely change, but at low input rates each
  layer passes on about half the rate it receives, so the top layers go quiet.
- **[derived]** Once the output layer is nearly silent it cannot emit bursts, so no error travels down, and
  nothing brings the rates back up.
- **Measured, none of these fixed it:** a higher gain (0.03, 0.04: all layers stay active for longer, accuracy
  still at chance), a stronger regulariser ($\gamma_R = 10^{-4}$ to $10^{-3}$: quieter, not livelier), feedback
  scale 1.0 or 0.3, and $\eta = 10^{-6}$ (the same decline, more slowly).
- **Open:** why the early drift is downward, and what keeps the paper's deep networks active.

