#!/usr/bin/env bash
# The production runs behind our version of Stuck et al. 2025, Fig. 3A (AI DISCLOSURE: written by Claude Opus).
#
#   bash src/burstlab/experiments/run_fig3.sh [first_seed] [n_seeds] [epochs]     # defaults: 0 1 100
#
# Three sweeps run side by side, on 10 cores in all (3 + 3 + 4 jobs):
#   fig3_signed_depth2  signed model, 1 to 4 hidden layers of 100          preset signed_deep
#                       (fig3_signed_depth, without the 2, holds one seed at the earlier learning rate of 1e-5)
#   fig3_signed_width   signed model, one hidden layer of 100 to 800       preset thesis
#   fig3_unsigned       unsigned model, all seven shapes                   preset unsigned_thesis
# Why these presets: replication notes §10. The signed model needs different settings for depth and for width.
#
# Finished runs are skipped, so the same command resumes an interrupted pass. To split seeds across machines,
# give each a different first_seed (e.g. `run_fig3.sh 3 2` runs seeds 3 and 4). Results go to runs/sweeps/.
# Draw the figure with: uv run python -m burstlab.experiments.fig3a (see its docstring).
set -u
first=${1:-0}; n=${2:-1}; epochs=${3:-100}
sw() { uv run python -m burstlab.experiments.sweep "$@" --grid --first-seed "$first" --seeds "$n" --base "protocol.epochs=$epochs"; }
sw --name fig3_signed_depth2 --preset signed_deep --jobs 3 --vary network.hidden_sizes=100,100x100,100x100x100,100x100x100x100 &
sw --name fig3_signed_width --preset thesis --jobs 3 --vary network.hidden_sizes=100,200,400,800 &
sw --name fig3_unsigned --preset unsigned_thesis --jobs 4 --vary network.hidden_sizes=100,100x100,100x100x100,100x100x100x100,200,400,800 &
wait
