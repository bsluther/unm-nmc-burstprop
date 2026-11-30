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

## 8. Deep networks go silent during training: the regulariser undershoots its target

Signed model, 4 hidden layers of 100 (`layered.py`), batch 100, $\eta = 10^{-5}$, gain 0.02. Short single-seed runs
(8,000–40,000 images) with instrumented scratch scripts, so these are leads with one seed behind them.

- **[paper]** The signed model reaches $95.9 \pm 0.1\%$ with 4 hidden layers (§4.1). Hidden units are regularised
  towards $\hat{E} = 20$ Hz with $\gamma_R = 10^{-5}$ (§3.4.2).
- **Measured:** an untrained 4-layer network is healthy: every layer fires at 35–50 Hz. After 2,000 training
  images the layer rates are about 13, 8, 4, 2 and 1 Hz (bottom to top) and accuracy stays at chance. Once the
  output layer is nearly silent it emits no bursts, so no error travels down.
- **Measured: the regulariser alone reproduces the collapse.** With the teacher and the feedback switched off,
  the layer rates after 8,000 images are 10, 7, 3, 1 and 0.3 Hz, the same as in full training. In a
  one-hidden-layer network the regulariser alone takes the hidden layer from 49 Hz to about 5 Hz, not to its
  20 Hz target.
- **[derived]** Size check: at 48 Hz, $R = 2\gamma_R(20 - 48) = -5.6 \times 10^{-4}$, so a fraction $5.6 \times 10^{-4}$
  of events are negative bursts. Over 2,000 images that lowers every first-layer weight by about
  $2.3 \times 10^{-5}$, which is 0.03 of the initial standard deviation, as measured. Because all 784 inputs fire
  at $\geq 20$ Hz, that small common shift lowers $\tilde{V}_s$ by about 0.8 of the threshold.
- **[hypothesis]** Why it undershoots: $R$ only acts when the neuron fires, and it reads the neuron's own 10 ms
  rate estimate at that moment. A neuron that is silent for most images and fires at 20 Hz for a few has a low
  mean rate, but reads 20 Hz whenever it is consulted. So the regulariser sets the rate *while active* to 20 Hz,
  and the mean rate ends up well below. Not yet tested directly.
- **Measured: the regulariser can't just be removed.** With $\gamma_R = 0$ the hidden rates run away (150 Hz with
  one hidden layer, 300–600 Hz with four), the output weights turn inhibitory, and the output layer goes
  permanently silent within 4,000 images. Training is a balance between the error feedback, which on net
  raises hidden rates, and the regulariser, which lowers them. With one hidden layer they balance near 22 Hz.
  In a deep network the lower layers get the full regulariser but little error feedback, and sink.
- **Measured: it is not sampling noise.** Replacing bursts by their probabilities (as in §2) leaves the
  4-layer collapse unchanged.
- **Measured, none of these fixed it in 8,000–16,000 images:** gain 0.03 or 0.04 (all layers stay active for
  longer, accuracy still at chance), a stronger regulariser (quieter), feedback scale 0.3 or 1.0, $\eta = 10^{-6}$.
- **Open:** what keeps the paper's deep networks active. Candidates to test: a higher hidden target rate, a
  gain tuned for sparse activity, and longer runs (`runs/sweeps/deep1`).

## 9. The thesis code listing differs from the paper's text

Stuck's MSc thesis (University of Ottawa, 2024, same title as the paper;
https://ruor.uottawa.ca/items/ce5774fc-f727-4c33-b8b9-b6f1bb25324e) prints its Python simulation in an appendix.
"L" numbers are the listing's own line numbers. The printed configuration is a demo (784-100-10, feedback
alignment, 1,000 samples per epoch), so it may not be the exact code behind the paper's figures. Items marked
**[thesis code]** were read from the listing and checked by us; nothing here has been run yet.

- **[thesis code] Integration (L54–55):** `V_s += -(V_s/tau)*dt + somatic_inputs`, and the same for `V_d`. Inputs
  are added without a $dt/\tau$ factor. So a spike of weight $w$ moves $\tilde{V}_s$ by $w$ (convention (c) of §5,
  where ours is $w/\tau_s$), and a continuous dendritic signal $I$ settles $\tilde{V}_d$ at $(\tau_d/dt)\,I = 10\,I$,
  ten times what eq. 5 gives and ten times ours.
- **[thesis code] Trace and rate (L80, L223):** the trace jumps by 1 per event. The regulariser and the teacher
  read it as `trace / tau`, which is in Hz, so the 20 / 200 Hz targets are consistent. Plasticity uses the raw
  trace with $\eta = 10^{-4}$, once per burst, one image at a time (L276). In our units that is $\eta = 10^{-8}$ per
  image, the value derived in §5.
- **[thesis code] Initial weights (L396–402):** standard deviation $10/\sqrt{n_{\text{pre}}}$. In our units that is
  gain 0.1, five times our 0.02.
- **[thesis code] Feedback scale (L283, L414):** forward weights times $n_{\text{lower}}/n_{\text{higher}}$: 10 from
  the output layer into a hidden layer of 100, and 1 between equal hidden layers. The paper's §3.7 wording gives
  the inverse (0.1).
- **[thesis code] Input (L14–31, L142–145):** each image is scaled so its pixels sum to 100 (mean intensity
  0.128), with no clipping, and a pixel fires at $200 \times$ intensity Hz. There is no 20 Hz floor in the listing,
  so black pixels are silent. The paper's §3.8 says 20–200 Hz.
- **[thesis code]** No bias, noise, homeostasis or weight clipping. $\gamma_T = 10^{-3}$, $\gamma_R = 10^{-5}$,
  targets 200 / 20 / 20 Hz, as in the paper.
- **[derived] The thesis conventions in our units:** gain 0.1; feedback scale $n_{\text{lower}}/n_{\text{higher}}$;
  $\gamma_T = 10^{-2}$ and $\gamma_R = 10^{-4}$ (the factor $\tau_d/dt$); $\eta = 10^{-8}$ per image ($10^{-6}$ at batch
  100); input rate $200 \times$ intensity with mean intensity 0.128, no floor, no clip.
- **[hypothesis]** This accounts for the scale gap of §7 (their error signals are near saturation, ours are
  far from it) and for §8: with weights five times larger, neurons are driven by fluctuations, fire on every
  image, and a small common shift in the weights can't silence them, while feedback about 500 times stronger
  than ours at "paper" scale dwarfs the regulariser in every layer.
- **[thesis code] Sign convention (L223, L271, L276):** the signals are $2\gamma(\hat{E} - \bar{E})$ and the weight
  update is $+\eta \times$ trace $\times$ bursts. That is "bursts potentiate", our convention (§1), not the
  paper's printed equations.
- **[thesis code] Unsigned feedback subtracts the baseline (L235, L254):** the hidden dendrites receive
  $(B_j - B_P S_j)$ through the feedback weights, not $B_j$ as in eq. 7. This removes the baseline leak of §2.
  Ours follows eq. 7 and does not subtract it yet.
- **[thesis code] Order within a step (L215–271):** layers are updated bottom-up, each hidden layer's dendrite
  gets the previous step's bursts from the layer above plus its regulariser, and the teaching signal comes
  from the output rate as it stood after the previous step. This matches `layered.run_training`. The signed
  model resets $\tilde{V}_d$ on a burst (L69); the threshold test is strict ($>$).
- **Measured (`presets.thesis`, batch 100, 10 epochs, 2 seeds; `runs/sweeps/thesis1`):** with one hidden layer
  the thesis conventions reach 94.0% and 93.4% and are still climbing by about 0.3 points per epoch (our tuned
  setting: 94.8% at 10 epochs). At ten times the learning rate training is unstable. With four hidden layers
  they do **not** train: accuracy 16–18%, and the first hidden layer falls from 176 Hz to 1 Hz with 95% of its
  neurons silent on a given image. So the thesis conventions alone don't explain the paper's deep results in
  our setup. Remaining differences: we average over batches of 100 where the code presents one image at a
  time, and the printed configuration is not a deep one.
- **Measured: batching is not the cause (`runs/sweeps/thesis_online_b1`, `thesis_online_b100`).** A four-layer
  network under `presets.thesis`, trained one image at a time ($\eta = 10^{-8}$) and in batches of 100
  ($\eta = 10^{-6}$), 2 seeds, 30,000 images: the layer rates agree to within 1 Hz at every checkpoint (for example
  3, 21, 8, 19, 7 Hz against 3, 21, 8, 20, 7 Hz), and both stay at chance. So batch 100 at a matched
  per-image learning rate reproduces online training here, and the four-layer failure is the same either way.
- **Measured: a port of the thesis listing behaves like our code.** We wrote a separate numpy version of the
  listing in its own units (a spike moves $\tilde{V}_s$ by $w$, trace jumps by 1, $\eta = 10^{-4}$, weights
  $10/\sqrt{n}$, one image at a time, signed, symmetric feedback) and ran it with the printed parameter values.
  Mean rate per layer, bottom to top, four hidden layers of 100:

  | Images seen | Port of the listing (seed 0) | `layered.py`, `presets.thesis`, batch 1 (seed 0) |
  |---|---|---|
  | 10,000 | 7, 42, 10, 39, 5 Hz | 9, 38, 12, 40, 6 Hz |
  | 20,000 | 3, 25, 7, 25, 4 Hz | 4, 25, 10, 25, 6 Hz |
  | 30,000 | 3, 20, 6, 19, 5 Hz | 3, 20, 8, 19, 7 Hz |

  Both stay at chance (8–12%), and a second seed of the port agrees. With one hidden layer the port reaches
  54% and 58% after 30,000 images, in line with ours (71% after 60,000). So our implementation and the unit
  conversions in `presets.thesis` reproduce the listing, and the listing with its printed settings does not
  train four hidden layers in the first 30,000 images. The paper's deep results must rest on something not
  printed: other settings, or behaviour over far more presentations (ours reached only 16–18% after 600,000).
  Caveat: the port and `layered.py` were written by the same reader of the listing, so a shared misreading is
  not excluded.
- **Measured:** the listing's indentation is lost in the extracted text, so the output-rate update could sit
  inside the output-layer branch or at the level of the layer loop. The port fails the same way under both
  readings (four layers, 20,000 images: 3, 24, 6, 23, 2 Hz).
- **First-principles review (a second reading of the listing and of our code, with small experiments):**
  - It found no material difference between `layered.run_training` and the listing, and checked every value
    in `presets.thesis`.
  - **[derived]** Because a neuron only learns on its own events, the expected update is
    $\Delta w_{ij} \propto r_i \tanh(\tilde{V}_{d,i})\,\tilde{E}_j$: the slope of the activation in the true
    gradient is replaced by the neuron's own rate $r_i$ at every layer. A silent neuron gets no update however
    large its error.
  - **[derived]** The regulariser alone settles where the event-weighted rate $E[r^2]/E[r]$ equals the target,
    so the mean rate is about (fraction of images the neuron is active on) $\times$ target. **Measured:** in a
    regulariser-only run under `presets.tuned`, the hidden layer ends at 5.0 Hz mean, active on 25% of
    neuron-images, at 20.1 Hz while active. This confirms the hypothesis of §8.
  - **[derived]** The presynaptic trace is non-negative and there are no biases, so each burst moves a
    neuron's drive the same way on every image: it can't lower its rate for one image without lowering it for
    all. The first layer suffers most because its inputs are fixed.
  - **Measured:** bursts multiply on the way down. Under `presets.thesis` at the start of training, 84%, 81%,
    65% and 26% of events are bursts in hidden layers 1 to 4, and in layer 1 their signs within a presentation
    agree no better than chance. Under `presets.tuned` the burst fraction also grows downward (0.3% at the
    top hidden layer to 5.8% at the bottom).
  - **Measured:** the output layer collapses separately: 46% of its events are negative bursts at the start
    under `presets.thesis`.
  - Suggested next steps, in its order: scan the hidden target rate (40–100 Hz); set the feedback scale between
    hidden layers so the burst fraction is flat with depth (about 0.2–0.3 under `presets.tuned`); protect the
    output layer; replace the event-gated regulariser with a rate-based one (a departure from the model).
- **Related work (from the papers and Payeur's code):** Payeur's spiking model rescues silent neurons
  explicitly: on each presynaptic spike, a weight is potentiated if the postsynaptic rate estimate is below
  2 Hz (`spikingburstprop/src/AdaptiveEBCPConnection.cpp`), and every compartment gets private noise. His
  rate model and BurstCCN (Greedy et al.) use sigmoid units with biases, which cannot go silent, and BurstCCN's
  deep results are rate-based. Only Stuck trains deep spiking Burstprop.

## 10. Best settings so far

Test accuracy after 10 epochs, batch 100 (`runs/sweeps/unsigned2_tuned`, `unsigned2_thesis`, `depthcheck`,
`deep3`). One seed unless noted.

- **Unsigned model: the thesis code's baseline-subtracted feedback is what makes it work.** One hidden layer,
  `presets.thesis` with the unsigned model:

  | Feedback sent down | Test accuracy |
  |---|---|
  | $B_j$ (eq. 7) | 14.0% |
  | $B_j - B_P S_j$ (thesis code) | 92.8% |

  Under `presets.tuned` the unsigned model still fails (39% at best, network nearly silent). This is now
  `presets.unsigned_thesis`. It also means the noise argument of §2 was incomplete: with the baseline removed
  and the thesis scales, sampling noise does not prevent learning.
- **Signed model, four hidden layers:** damping the feedback between hidden layers and strengthening the
  teacher helps. With gain 0.04, hidden target 80 Hz and feedback scale 1.0 into the top hidden layer:

  | Feedback scale between hidden layers | $\gamma_T$ | Test accuracy (2 seeds) |
  |---|---|---|
  | 0.3 | $3 \times 10^{-3}$ | 91.7%, 89.9% |
  | 1.0 | $10^{-3}$ | 85.8%, 75.4% |
  | 0.3 | $10^{-3}$ | 78.2%, 77.8% |
  | 1.0 | $3 \times 10^{-3}$ | 48.6%, 22.3% |

  A hidden target of 120 Hz was no better than 80 Hz. The best row is `presets.signed_deep`.
- **Signed model, shallower networks with the deep setting** (gain 0.04, target 80 Hz, feedback 1.0,
  $\gamma_T = 10^{-3}$): 94.0% with one hidden layer, 91.9% with two, 88.2% with three. So accuracy falls with
  depth, as in the paper, but faster (paper: 97.2% at one layer, 95.9% at four, after 100 epochs).
- **Both presets on all seven shapes of Fig. 3A** (`runs/sweeps/validate_signed`, `validate_unsigned`,
  `width_tune_*`), test accuracy after 10 epochs, one seed:

  | Hidden layers | Signed, `signed_deep` | Signed, `thesis` | Unsigned, `unsigned_thesis` |
  |---|---|---|---|
  | 100 | 94.6% | 94.0% | 92.8% |
  | 100 $\times$ 2 | 93.8% | | 91.5% |
  | 100 $\times$ 3 | 93.2% | | 74.0% |
  | 100 $\times$ 4 | 89.9% | 16–18% | 9.7% |
  | 200 | 92.7% | 94.3% | 93.9% |
  | 400 | 89.4% (unstable) | 95.4% | 94.2% |
  | 800 | 54.3% (unstable) | 95.5% | 93.0% |

  The signed model needs different settings on the two axes: `signed_deep` for depth, where `thesis` fails, and
  `thesis` for width, where `signed_deep` swings by tens of points between epochs (a lower learning rate,
  $3 \times 10^{-6}$, steadies it at 400 but not fully at 800). The unsigned model is steady and improves
  slightly with width, and degrades with depth to chance at four layers (paper: 64%).
- **Production runs for Fig. 3A** use these three columns: `experiments/run_fig3.sh`, drawn by
  `experiments/fig3a.py`.
- **Measured: `signed_deep` needed a lower learning rate for long runs.** In the first production pass
  (`runs/sweeps/fig3_signed_depth`, $\eta = 10^{-5}$, seed 0, 100 epochs) the two-layer network peaked at 94.1%
  near epoch 8 and ended at 76.2%, with its top hidden layer drifting up to about 120 Hz; three layers ended at
  90.5% after peaking at 94.1%. The 10-epoch validation above was too short to show this. At $\eta = 3 \times 10^{-6}$
  the two-layer network is steady and reaches 96.2% after 40 epochs (`runs/sweeps/depth_stability`; with
  $\gamma_T = 10^{-3}$ it is also steady but lower, 94.6%). `presets.signed_deep` now uses $3 \times 10^{-6}$, and
  the production depth runs were restarted as `runs/sweeps/fig3_signed_depth2`.
- **Measured: damping the feedback between hidden layers does not rescue the unsigned model at depth**
  (`runs/sweeps/unsigned_depth_tune`, `presets.unsigned_thesis`, 30 epochs, one seed). With two hidden layers,
  a scale of 0.3 gives 91.6%, 0.1 gives 76.8% and 0.03 gives 65.4% (undamped: about 88–92%). With four hidden
  layers all three stay at chance (11–12%) with the first layer near 1 Hz.

