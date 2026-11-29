"""Tests for the dataset loaders (burstlab/data.py). AI DISCLOSURE: written by Claude Opus.

These need MNIST on disk and are skipped when it isn't there. Run any experiment that uses
data.mnist_loaders (e.g. `uv run python -m burstlab.experiments.encoder_demo`) to download it.
"""

import pytest
import torch

from burstlab.data import DATA_ROOT, mnist_loaders

needs_mnist = pytest.mark.skipif(
    not (DATA_ROOT / "MNIST" / "raw").exists(), reason="MNIST not downloaded into data/"
)


@needs_mnist
def test_batches_are_flat_images_in_zero_to_one_with_integer_labels():
    train, test = mnist_loaders(batch_size=32, download=False)
    assert len(train.dataset) == 60_000 and len(test.dataset) == 10_000
    images, labels = next(iter(train))
    assert images.shape == (32, 784) and images.dtype == torch.float32
    assert images.min() == 0.0 and images.max() == 1.0
    assert labels.shape == (32,) and labels.dtype == torch.int64
    assert labels.min() >= 0 and labels.max() <= 9


@needs_mnist
def test_training_order_is_shuffled_and_fixed_by_the_seed():
    first = [next(iter(mnist_loaders(16, seed=s, download=False)[0]))[1] for s in (0, 0, 1)]
    assert torch.equal(first[0], first[1])
    assert not torch.equal(first[0], first[2])


@needs_mnist
def test_test_set_keeps_its_order():
    _, test = mnist_loaders(batch_size=8, download=False)
    labels = next(iter(test))[1]
    assert labels.tolist() == [7, 2, 1, 0, 4, 1, 4, 9]  # the first eight MNIST test labels
