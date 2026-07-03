"""随机标签生成与管理"""
import numpy as np
import torch
from torch.utils.data import Dataset


class RandomLabelDataset(Dataset):
    """
    包装原始数据集，将指定比例的样本标签替换为随机标签。
    保持随机标签在训练过程中固定（使用固定的随机种子）。
    """

    def __init__(self, base_dataset: Dataset, random_ratio: float = 0.5,
                 num_classes: int = 10, seed: int = 42):
        """
        Args:
            base_dataset: 原始数据集
            random_ratio: 被替换为随机标签的样本比例
            num_classes: 标签类别数
            seed: 随机种子（确保标签固定）
        """
        self.base_dataset = base_dataset
        self.random_ratio = random_ratio
        self.num_classes = num_classes

        n = len(base_dataset)
        rng = np.random.RandomState(seed)

        # 决定哪些样本使用随机标签
        n_random = int(n * random_ratio)
        self.random_indices = set(rng.choice(n, size=n_random, replace=False).tolist())

        # 为被选中的样本生成固定的随机标签
        self.random_labels = {}
        for idx in self.random_indices:
            self.random_labels[idx] = rng.randint(0, num_classes)

    def __len__(self) -> int:
        return len(self.base_dataset)

    def __getitem__(self, idx: int):
        image, true_label = self.base_dataset[idx]

        if idx in self.random_indices:
            label = self.random_labels[idx]
        else:
            label = true_label

        return image, label, true_label, int(idx in self.random_indices)


class RLPHLabelDataset(Dataset):
    """
    为 RLPH 训练生成完全随机的标签。
    每个样本都有一个固定的随机标签，与原始标签完全无关。
    """

    def __init__(self, base_dataset: Dataset, num_classes: int = 10, seed: int = 12345):
        self.base_dataset = base_dataset
        rng = np.random.RandomState(seed)
        self.random_labels = rng.randint(0, num_classes, size=len(base_dataset))

    def __len__(self) -> int:
        return len(self.base_dataset)

    def __getitem__(self, idx: int):
        image, true_label = self.base_dataset[idx]
        random_label = int(self.random_labels[idx])
        return image, random_label
