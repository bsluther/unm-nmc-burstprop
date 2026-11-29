"""Datasets: images and labels, before any spike encoding (Stuck et al. 2025, §3.8).

AI DISCLOSURE: this file was written by Claude Opus, from a design discussion with Brian Luther. Data loading is
infrastructure (architecture §5).

Nothing here is specific to spiking networks. It's the standard torchvision dataset in a standard DataLoader,
with each image flattened to a vector of 784 intensities in 0..1. Turning those into spikes happens later, in
the training loop, with encoders.pixels_to_rates and encoders.poisson_spikes.
"""

from pathlib import Path

import torch
from torch import Tensor
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

# Git-ignored (architecture §11). Relative to where you run from, which should be the repo root.
DATA_ROOT = Path("data")


def flatten(image: Tensor) -> Tensor:
    """(1, 28, 28) -> (784,). A named function, not a lambda, so DataLoader workers can pickle it."""
    return image.reshape(-1)


def mnist_loaders(
    batch_size: int,
    root: Path = DATA_ROOT,
    seed: int = 0,
    download: bool = True,
) -> tuple[DataLoader, DataLoader]:
    """The MNIST training set (60,000 images) and test set (10,000) as two DataLoaders.

    Each batch is (images, labels):
        images  (batch, 784) float32, intensities in 0..1 (0 is black background, 1 is white ink)
        labels  (batch,)     int64, the digit 0..9

    The training loader reshuffles every epoch, in an order fixed by `seed`. The test loader keeps the dataset's
    order. The last training batch may be smaller than batch_size (60,000 isn't a multiple of most sizes).

    With download=True the files are fetched into `root` the first time (about 12 MB to download, 65 MB on disk) and reused afterwards.
    """
    # ToTensor scales the stored 0..255 integers to 0..1 floats.
    to_vector = transforms.Compose([transforms.ToTensor(), flatten])
    train = datasets.MNIST(str(root), train=True, download=download, transform=to_vector)
    test = datasets.MNIST(str(root), train=False, download=download, transform=to_vector)
    shuffle_order = torch.Generator().manual_seed(seed)
    return (
        DataLoader(train, batch_size=batch_size, shuffle=True, generator=shuffle_order),
        DataLoader(test, batch_size=batch_size, shuffle=False),
    )
