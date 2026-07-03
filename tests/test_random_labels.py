"""随机标签生成测试"""
import torch
import numpy as np

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.random_labels import RandomLabelDataset, RLPHLabelDataset
from torch.utils.data import TensorDataset


def _make_dummy_dataset(n=100, num_classes=10):
    images = torch.randn(n, 3, 32, 32)
    labels = torch.randint(0, num_classes, (n,))
    return TensorDataset(images, labels)


def test_random_label_dataset_ratio():
    base = _make_dummy_dataset(1000)
    dataset = RandomLabelDataset(base, random_ratio=0.5, num_classes=10, seed=42)
    assert len(dataset) == 1000

    random_count = sum(1 for i in range(len(dataset)) if dataset[i][3] == 1)
    assert 450 <= random_count <= 550  # approximately 50%


def test_random_label_dataset_deterministic():
    base = _make_dummy_dataset(100)
    d1 = RandomLabelDataset(base, random_ratio=0.5, seed=42)
    d2 = RandomLabelDataset(base, random_ratio=0.5, seed=42)

    for i in range(len(d1)):
        assert d1[i][1] == d2[i][1]  # labels should be identical


def test_rlph_label_dataset():
    base = _make_dummy_dataset(100)
    dataset = RLPHLabelDataset(base, num_classes=10, seed=123)
    assert len(dataset) == 100

    _, label = dataset[0]
    assert 0 <= label < 10


def test_rlph_label_dataset_all_random():
    base = _make_dummy_dataset(500, num_classes=10)
    dataset = RLPHLabelDataset(base, num_classes=10, seed=42)

    labels = [dataset[i][1] for i in range(len(dataset))]
    unique = set(labels)
    assert len(unique) == 10  # all classes should be represented


if __name__ == "__main__":
    test_random_label_dataset_ratio()
    test_random_label_dataset_deterministic()
    test_rlph_label_dataset()
    test_rlph_label_dataset_all_random()
    print("All random label tests passed!")
