import torch
from torch.utils.data import TensorDataset

from src.data.datasets import make_subset


def _make_dataset(n: int = 20) -> TensorDataset:
    images = torch.randn(n, 3, 32, 32)
    labels = torch.arange(n)
    return TensorDataset(images, labels)


def test_make_subset_returns_original_when_size_is_none():
    dataset = _make_dataset()

    subset = make_subset(dataset, subset_size=None, seed=42)

    assert subset is dataset


def test_make_subset_is_deterministic_and_bounded():
    dataset = _make_dataset(20)

    subset_a = make_subset(dataset, subset_size=5, seed=42)
    subset_b = make_subset(dataset, subset_size=5, seed=42)

    assert len(subset_a) == 5
    assert subset_a.indices == subset_b.indices
    assert max(subset_a.indices) < len(dataset)


def test_make_subset_returns_original_when_size_exceeds_dataset():
    dataset = _make_dataset(5)

    subset = make_subset(dataset, subset_size=10, seed=42)

    assert subset is dataset
