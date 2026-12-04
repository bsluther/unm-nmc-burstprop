AI DISCLOSURE: this file was written by Claude at Brian Luther's request.

# Experiment record: Figure 3A round (29 November to 3 December 2026)

This is the permanent record of the first round of MNIST experiments for the Stuck et al. 2025 replication.
It says what was run, where every result is on disk, what each exploratory sweep was for, and what is still
open. It is written so that a later reader, human or agent, can find a result without rerunning it.

Related documents, and what each is for:

- [`status-2026-11-29.md`](status-2026-11-29.md): the same round told as a story, with explanations of the
  findings. Read it for understanding.
- [`design/replication-notes.md`](design/replication-notes.md): the measurements behind each finding, cited
  here by section (§).
- [`design/architecture.md`](design/architecture.md): the design decisions of the code.

All numbers below are test accuracy on the 10,000 MNIST test images, unless a line says otherwise. Every number
was read back from the run folders or the summary files when this record was written (3 December 2026).

## 1. What this round set out to do

Reproduce Figure 3A of Stuck et al. 2025: test error on rate-coded MNIST with symmetric feedback, for the
signed and unsigned Burstprop models and a backprop-through-time (BPTT) baseline.

- A1: test error against depth, 1 to 4 hidden layers of 100 neurons.
- A2: test error against width, one hidden layer of 100, 200, 400 or 800 neurons.
- A3: learning curves for 4 hidden layers of 100.

The paper's text states only four Burstprop numbers (§4.1): signed 97.2% and unsigned 96.8% with one hidden
layer of 100, and signed 95.9% and unsigned 64% with four. It also states BPTT at 97.7% and 84%.

## 2. Final results

### Burstprop (ours)

100 epochs. Mean $\pm$ standard error over 4 seeds, except the two 800-neuron entries, which have 3.

| Hidden layers | Signed | Unsigned | Paper, signed / unsigned |
|---|---|---|---|
| 100 | $96.2 \pm 0.1\%$ | $95.5 \pm 0.1\%$ | 97.2% / 96.8% |
| 100 $\times$ 2 | $95.6 \pm 0.4\%$ | $87.0 \pm 0.8\%$ | |
| 100 $\times$ 3 | $95.7 \pm 0.1\%$ | $52.7 \pm 1.5\%$ | |
| 100 $\times$ 4 | $95.3 \pm 0.2\%$ | $26.3 \pm 4.0\%$ | 95.9% / 64% |
| 200 | $96.9 \pm 0.1\%$ | $96.8 \pm 0.1\%$ | |
| 400 | $97.3 \pm 0.1\%$ | $97.3 \pm 0.1\%$ | |
| 800 | $97.7 \pm 0.1\%$ | $97.5 \pm 0.1\%$ | |

The signed entry for one hidden layer of 100 is from the depth sweep. The width sweep uses a different
setting (section 3) and gives $96.1 \pm 0.1\%$ for the same network.

- Figure: `runs/fig3a.png`. Numbers: `runs/fig3a_summary.csv`.
- Redraw with the command in the docstring of `experiments/fig3a.py`.

### BPTT baseline (Dan Thompson's runs)

100 epochs, 10 seeds, from `runs/baseline/a1.json` and `a2.json`.

| Hidden layers | BPTT (ours) | Paper |
|---|---|---|
| 100 | $94.7 \pm 0.1\%$ | 97.7% |
| 100 $\times$ 2 | $94.9 \pm 0.1\%$ | |
| 100 $\times$ 3 | $94.4 \pm 0.1\%$ | |
| 100 $\times$ 4 | $93.9 \pm 0.2\%$ | 84% |
| 200 | $95.2 \pm 0.1\%$ | |
| 400 | $95.9 \pm 0.0\%$ | |
| 800 | $96.4 \pm 0.0\%$ | |

Dan's combined figure is `runs/Fig3Done.png`. It was not opened when this record was
written, so what it shows is not described here.

### What the results say

- The signed model follows the paper's pattern and is within about a point of its numbers at one and at four
  hidden layers.
- Accuracy rises with width for all three algorithms.
- The unsigned model degrades with depth as in the paper, but much further (26% against 64% at four layers).
- Our BPTT baseline is about three points below the paper's at one hidden layer, and does not show the
  paper's fall to 84% at four layers. Nobody has looked into either difference.

## 3. Settings used for the final runs

Settings are named bundles in `src/burstlab/presets.py`. Every run also writes its full configuration to
`config.json` in its own folder, so the preset name never has to be trusted.

| Panel and model | Preset | Sweep folder under `runs/sweeps/` |
|---|---|---|
| Depth, signed | `signed_deep` | `fig3_signed_depth2` |
| Width, signed | `thesis` | `fig3_signed_width` |
| Depth and width, unsigned | `unsigned_thesis` | `fig3_unsigned` |

The presets, in our units (a batch of 100 with $\eta$ scaled by 100 matches one image at a time, §5 and §9):

| | `tuned` | `thesis` | `signed_deep` |
|---|---|---|---|
| Initial weight gain | 0.02 | 0.1 | 0.04 |
| $\eta$ at batch 100 | $10^{-5}$ | $10^{-6}$ | $3 \times 10^{-6}$ |
| Feedback scale | paper's rule (0.1) | lower / higher layer size (10) | 1.0 into the top hidden layer, 0.3 between hidden layers |
| $\gamma_T$ | $10^{-3}$ | $10^{-2}$ | $3 \times 10^{-3}$ |
| $\gamma_R$ | $10^{-5}$ | $10^{-4}$ | $10^{-5}$ |
| Hidden target rate | 20 Hz | 20 Hz | 80 Hz |
| Input | 20 to 200 Hz, mean-normalised and clipped | 200 Hz $\times$ intensity, no floor | as `tuned` |

`unsigned_thesis` is `thesis` with the unsigned model and feedback of $B_j - 0.5\,S_j$
(`unsigned_feedback="bursts_minus_baseline"`).

Things a reader of the figure must be told:

- The signed model uses one preset for the depth panel and another for the width panel. No single signed
  setting was found that covers both.
- `signed_deep` is our own tuning. It is neither the paper's values nor the thesis code's.
- All runs train in batches of 100. The paper presents one image at a time.
- The paper used 10 seeds; Burstprop here has 4 (3 at 800 neurons).

BPTT baseline settings (`experiments/baseline.py`): Norse LIF neurons, logistic-sigmoid surrogate gradient
with slope 5, cross-entropy on output spike counts, Adam with learning rate $2 \times 10^{-4}$, batch 100,
the same input encoder as `tuned`.

## 4. How the runs were made

- Launcher: `src/burstlab/experiments/run_fig3.sh <first_seed> <n_seeds> <epochs>`. It calls
  `experiments/sweep.py` three times, once per sweep folder above. Each seed was one call:
  `run_fig3.sh 0 1 100`, then seeds 1, 2 and 3.
- `sweep.py` skips any run whose folder already has a `done` file, so rerunning a command only fills gaps.
- Machine: Brian's laptop, CPU only, one thread per run, about 10 runs in parallel.
- Time per 100-epoch run, from the `seconds` field of `metrics.jsonl` (seeds 0 to 2): about 1 hour for one
  hidden layer of 100, about 1.6 hours for four layers, and about 3 hours for 800 neurons.
- Layout of a run folder: `config.json`, `metrics.jsonl` (one line per epoch, epoch 0 is untrained),
  `final.pt` (weights), `done` (written last). Read metrics with `pandas.read_json(path, lines=True)`.
- Run folder path: `runs/sweeps/<sweep>/<what was varied>/seed<k>/`.

Timeline of the production run:

| When | What |
|---|---|
| 29 Nov, 9:47 pm | Seed 0 started. |
| 29 Nov, 11:22 pm | Signed depth runs restarted with $\eta = 3 \times 10^{-6}$ in `fig3_signed_depth2` (section 6, item 9). |
| 30 Nov, 1:38 am | Seed 0 complete. |
| 30 Nov, 5:01 am | Seed 1 complete. |
| 30 Nov, 7:07 am | Seed 2 complete. Three full seeds, no failed runs. |
| 30 Nov, about 12:30 pm | Seed 3 stopped by request with 13 of 15 runs finished. |

## 5. Map of `runs/`

Final results:

| Path | Contents |
|---|---|
| `runs/fig3a.png`, `runs/fig3a_summary.csv` | Our Figure 3A and its numbers. The BPTT line in it is the paper's, not Dan's. |
| `runs/sweeps/fig3_signed_depth2/` | Signed, depth 1 to 4, seeds 0 to 3. 16 runs, all finished. |
| `runs/sweeps/fig3_signed_width/` | Signed, width 100 to 800, seeds 0 to 3. 15 finished. |
| `runs/sweeps/fig3_unsigned/` | Unsigned, all 7 networks, seeds 0 to 3. 27 finished. |
| `runs/baseline/` | Dan's BPTT runs: 7 networks, 10 seeds, with `a1.json`, `a2.json` and their figures. |

Leftovers that are not results:

- `runs/sweeps/fig3_signed_width/network.hidden_sizes=800/seed3/` and
  `runs/sweeps/fig3_unsigned/network.hidden_sizes=800/seed3/`: cancelled at epochs 86 and 87 of 100. They
  have no `done` file, so `fig3a.py` ignores them. Not in git.
- `runs/sweeps/fig3_signed_depth/`: the first signed depth attempt at $\eta = 10^{-5}$, kept as evidence of
  the late decline (section 6, item 9). Do not plot it.
- A second copy of the BPTT run was started on Brian's laptop with 200 epochs and stopped once Dan's had
  finished. Its one finished run was replaced by Dan's in the merge (section 8), and its partial runs were
  moved out of the repo. Nothing of it remains under `runs/baseline/`.
- `runs/check10/` and `runs/timing/`: Dan's short BPTT trials (10 epochs and 1 epoch).

## 6. Exploratory sweeps: what each was for and what it found

All under `runs/sweeps/`. Each folder has a `summary.csv`. Accuracies are after the last epoch; where two
values are given they are two seeds. These are in the order they were run.

| # | Folder | Question | Setup | Result |
|---|---|---|---|---|
| 1 | `plateau1` | Why does one hidden layer stall near 91%? | `tuned`, one setting changed at a time, 10 epochs, 2 seeds | Feedback scale is the lever: 0.1 gives 90.9%, 0.3 gives 93.0%, 1.0 gives 95.0%. $\gamma_T = 3 \times 10^{-3}$ gives 93.6%. Raising $\gamma_R$ to $10^{-3}$ destroys learning (21%). Gain, $\eta$ and input normalisation barely matter. (§7) |
| 2 | `plateau2` | Do feedback scale and $\gamma_T$ combine? | Grid of feedback scale 1, 3, 10 by $\gamma_T$ $10^{-3}$, $3 \times 10^{-3}$, $10^{-2}$ | Best is scale 1.0 with $\gamma_T = 3 \times 10^{-3}$: 95.5%, 95.2%. Raising both together is unstable. (§7) |
| 3 | `signed100` | How far does one hidden layer go in 100 epochs? | `tuned` with feedback scale 1.0, 5 seeds, with and without $\gamma_T = 3 \times 10^{-3}$ | 95.8% to 96.4%, and 96.0% to 96.6% with the stronger teacher. |
| 4 | `deep1` | Can four layers be kept alive? | Grid of gain, hidden target rate, feedback scale; 5 epochs | Target 20 Hz stays near chance. Gain 0.04 with target 80 Hz and scale 1.0 reaches 72.5%. (§8) |
| 5 | `deep2` | Push the same direction further. | Grid of gain 0.04 to 0.08, target 80 or 160 Hz, $\gamma_R$; 10 epochs | Tops out near 86%. More gain or a higher target does not help. |
| 6 | `depthcheck` | Does the deep setting still work at depth 1 to 3? | Gain 0.04, target 80 Hz, 10 epochs | 94.0%, 91.9%, 88.2%. |
| 7 | `thesis1` | Do the thesis code's conventions work? | `thesis` preset, 1 and 4 layers, two values of $\eta$, 2 seeds | One layer: 94.0% at $\eta = 10^{-6}$, unstable at $10^{-5}$. Four layers: 12% to 18% at both. (§9) |
| 8 | `thesis_online_b1`, `thesis_online_b100` | Is batching the reason four layers fail under `thesis`? | Four layers, batch 1 against batch 100, 10,000 images per epoch, 3 epochs | Both stay at chance (10% to 11%). Batching is not the cause. (§9) |
| 9 | `unsigned2_thesis`, `unsigned2_tuned` | Does $B_j - 0.5\,S_j$ feedback fix the unsigned model? | One layer, 10 epochs, with and without the subtraction | Under `thesis`: 14.0% without, 92.8% with. Under `tuned`: at best 39%. This is where `unsigned_thesis` comes from. (§10) |
| 10 | `deep3` | Does damping feedback between hidden layers help the signed model at four layers? | Grid of hidden feedback scale 0.3 or 1.0, target 80 or 120 Hz, $\gamma_T$; 2 seeds | Best is scale 0.3, target 80 Hz, $\gamma_T = 3 \times 10^{-3}$: 89.9%, 91.7%. This became `signed_deep`. (§10) |
| 11 | `width_tune_deep`, `width_tune_deep400`, `width_tune_thesis` | Which signed setting is steady at width? | `signed_deep` at 800 and 400 neurons with lower $\eta$ or $\gamma_T$; `thesis` at 200, 400, 800 | `signed_deep` at $\eta = 10^{-5}$ falls apart at 800 (54.3% after peaking at 90.4%). `thesis` is steady: 94.3%, 95.4%, 95.5%. So the width panel uses `thesis`. (§10) |
| 12 | `validate_signed`, `validate_unsigned` | Dress rehearsal of all 7 networks before the long run. | The final presets, 10 epochs, 1 seed | Table in `status-2026-11-29.md`, Topic 5. Signed validation used $\eta = 10^{-5}$ for depth. |
| 13 | `fig3_signed_depth` then `depth_stability` | Why did the two-layer signed run decline during the long run? | First attempt at $\eta = 10^{-5}$; then two layers for 40 epochs at $3 \times 10^{-6}$ | At $10^{-5}$ two layers peak at 94.1% and end at 76.2%; four layers peak at 93.0% and end at 80.0%. At $3 \times 10^{-6}$ two layers reach 96.2% and hold. `signed_deep` was changed and the depth runs restarted. |
| 14 | `unsigned_depth_tune` | Does damping hidden feedback rescue the unsigned model at depth? | `unsigned_thesis` with hidden feedback scale 0.03, 0.1, 0.3; 2 and 4 layers; 30 epochs | No. Two layers get worse as the scale falls (91.6% at 0.3, 65.4% at 0.03). Four layers stay at 12%. |

Experiments that left no folder in the repo, because they were run from scratch scripts:

- **Independent port of the thesis code.** The appendix listing of Stuck's MSc thesis was transcribed into
  its own units and run, to check our reading of it. It agrees with our `thesis` preset to within a few
  hertz of firing rate, and also fails at four layers. Brian asked that the script stay out of the repo.
  Its results are recorded in §9.
- **Noise ablations.** Replacing bursts by their probabilities did not fix the unsigned model or the deep
  collapse. Recorded in §2, §8 and §10.
- **Batch size.** Batch 100 with $\eta$ scaled by 10 learns the same curve as batch 10 (§5), and matches
  one image at a time in the test of item 8 (§9).
- **Thread count.** One thread per run, with about 10 runs side by side, gave the most work per hour. This
  was measured in the session but is not written up in the replication notes.

## 7. Findings to carry forward

Each is explained in `status-2026-11-29.md` and measured in the replication notes.

1. **The thesis code differs from the paper's text**, in weight scale, feedback scale, signal strength,
   input coding and the unsigned feedback. Where they disagree we follow the code. (§9)
2. **The unsigned model needs $B_j - 0.5\,S_j$ as its feedback**, not the raw bursts of the paper's eq. 7.
   (§2, §10)
3. **A neuron that stops firing cannot learn**, because every learning signal acts through its own events.
4. **The regulariser holds the rate a neuron has while it is firing, not its average rate.** With a 20 Hz
   target this drives deep networks silent. Removing it makes the hidden layers run away. (§8)
5. **Settings come in bundles.** Moving one value from `thesis` into `tuned`, or the reverse, usually breaks
   the run.
6. **Ten epochs is not long enough to judge stability.** The decline in item 13 above appeared only after
   epoch 8 and was missed by the 10-epoch validation.

## 8. Open items and loose ends

Science:

- **Unsigned model at depth.** 26% against the paper's 64% at four layers. One idea was tried and failed
  (item 14). What the authors did for their deep runs is unknown, since the thesis code's printed settings
  fail at four layers. Asking the authors is the obvious next step.
- **BPTT baseline against the paper.** Ours is lower at one layer and much higher at four. Not investigated.
- **One signed setting for both panels.** Not found.
- **Seeds.** 4 against the paper's 10 for Burstprop.
- **Other figures.** Feedback alignment (Fig. 4), low-resolution weights (Fig. 5), sparsity and other
  datasets have not been started.

Repository state on 3 December 2026:

- Dan's baseline results and figures were merged into local `main` on 3 December. The merge conflicted at
  `runs/baseline/runs/100/seed0/`, where local commit `c6cd8cf` had added a run from the stopped local copy
  (200 epochs). Dan's 100-epoch run was kept, so the folder matches his other nine seeds.
- Local `main` is 5 commits ahead of `origin/main` and has not been pushed.
- Local commit `9c3ed6d` adds checkpoint-and-resume and an all-networks mode to `baseline.py`, with a test.
  Dan's results were made with the version before it.
- `experiments/fig3a.py` does not read the baseline results. Its BPTT marks are the paper's two stated
  values.
- Uncommitted when this was written: this file, edits to `status-2026-11-29.md`, the partial run folders
  listed in section 5, and the `summary.csv` files of the four `fig3_*` sweeps.

## 9. Code written this round

| File | Role |
|---|---|
| `encoders.py`, `data.py` | Pixel intensities to Poisson event trains; MNIST loaders. |
| `burst_cell.py` | One timestep of a Burstprop neuron, signed and unsigned (written by Brian). |
| `reference.py` | The 784-100-10 network written out line by line; all parameter tuples. |
| `layered.py` | The same loop for any number of hidden layers, tested bit for bit against `reference.py`. |
| `presets.py` | The named bundles of section 3. |
| `experiments/train_mnist.py` | One training run; writes a run folder. |
| `experiments/sweep.py` | Many runs side by side, restartable. |
| `experiments/fig3a.py`, `experiments/run_fig3.sh` | The figure and the production launcher. |
| `experiments/baseline.py` | BPTT baseline (written by Dan). |
| `experiments/memorize.py`, `init_rates.py`, `encoder_demo.py` | Small diagnostics used along the way. |

Tests are in `tests/burstlab/`; run them with `uv run pytest tests/burstlab -q`.
