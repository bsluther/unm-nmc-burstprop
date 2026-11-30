"""An interrupted BPTT baseline run must carry on to the same result (experiments/baseline.py).
AI DISCLOSURE: written by Claude Opus.

Needs MNIST on disk; skipped otherwise.
"""

import json

import pytest
import torch

from burstlab.data import DATA_ROOT
from burstlab.experiments import baseline

needs_mnist = pytest.mark.skipif(
    not (DATA_ROOT / "MNIST" / "raw").exists(), reason="MNIST not downloaded into data/"
)


def rows_of(run_dir):
    rows = [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text().splitlines()]
    for row in rows:
        row.pop("seconds")  # wall-clock time is the one thing allowed to differ
    return rows


@needs_mnist
def test_a_run_interrupted_after_two_epochs_resumes_to_the_same_result(tmp_path, monkeypatch):
    torch.set_num_threads(1)
    cfgs = [
        baseline.BaselineConfig(
            hidden_sizes=(20,), epochs=3, train_limit=400, test_limit=200, seed=s
        )
        for s in (0, 1)
    ]
    straight = [tmp_path / "straight" / f"seed{c.seed}" for c in cfgs]
    baseline.train(cfgs, straight, verbose=False)

    # The same run, cut off while epoch 3 is being evaluated: epochs 1 and 2 are checkpointed.
    broken = [tmp_path / "broken" / f"seed{c.seed}" for c in cfgs]
    real_evaluate, calls = baseline.evaluate, {"n": 0}

    def evaluate_then_fail(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 4:  # calls 1-3 are epochs 0, 1, 2
            raise KeyboardInterrupt
        return real_evaluate(*args, **kwargs)

    monkeypatch.setattr(baseline, "evaluate", evaluate_then_fail)
    with pytest.raises(KeyboardInterrupt):
        baseline.train(cfgs, broken, verbose=False)
    assert (broken[0] / "checkpoint.pt").exists() and not (broken[0] / "done").exists()
    assert len(rows_of(broken[0])) == 3  # epochs 0, 1, 2 survived the interruption

    monkeypatch.setattr(baseline, "evaluate", real_evaluate)
    baseline.train(cfgs, broken, verbose=False)  # the same call again picks up the checkpoint

    for a, b in zip(straight, broken):
        assert (b / "done").exists() and not (b / "checkpoint.pt").exists()
        assert rows_of(a) == rows_of(b)
        wa, wb = torch.load(a / "final.pt"), torch.load(b / "final.pt")
        assert all(torch.equal(x, y) for x, y in zip(wa["weights"], wb["weights"]))


@needs_mnist
def test_a_checkpoint_from_different_settings_is_ignored(tmp_path, monkeypatch):
    torch.set_num_threads(1)
    cfg = baseline.BaselineConfig(hidden_sizes=(20,), epochs=1, train_limit=200, test_limit=100)
    run_dir = tmp_path / "run"
    real_evaluate, calls = baseline.evaluate, {"n": 0}

    def fail_on_third(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 3:
            raise KeyboardInterrupt
        return real_evaluate(*args, **kwargs)

    monkeypatch.setattr(baseline, "evaluate", fail_on_third)
    with pytest.raises(KeyboardInterrupt):
        baseline.train([cfg._replace(epochs=2)], [run_dir], verbose=False)
    monkeypatch.setattr(baseline, "evaluate", real_evaluate)
    rows = baseline.train(
        [cfg._replace(lr=1e-3)], [run_dir], verbose=False
    )  # other settings: start over
    assert [r["epoch"] for r in rows[0]] == [0, 1]
