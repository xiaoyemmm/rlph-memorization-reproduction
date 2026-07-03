"""数据集加载"""
import torch
from torch.utils.data import DataLoader, Dataset, Subset
import torchvision
import torchvision.transforms as transforms


def get_cifar_transforms(dataset: str = "cifar10", train: bool = True):
    if train:
        return transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
        ])
    else:
        return transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
        ])


def get_dataset(dataset: str = "cifar10", data_dir: str = "./data", train: bool = True):
    transform = get_cifar_transforms(dataset, train)
    if dataset == "cifar10":
        return torchvision.datasets.CIFAR10(
            root=data_dir, train=train, download=True, transform=transform
        )
    elif dataset == "cifar100":
        return torchvision.datasets.CIFAR100(
            root=data_dir, train=train, download=True, transform=transform
        )
    else:
        raise ValueError(f"Unsupported dataset: {dataset}")


def make_subset(dataset: Dataset, subset_size: int | None = None, seed: int = 42):
    """Return a deterministic subset for smoke tests, or the original dataset."""
    if subset_size is None or subset_size >= len(dataset):
        return dataset
    if subset_size <= 0:
        raise ValueError(f"subset_size must be positive, got {subset_size}")

    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(len(dataset), generator=generator)[:subset_size].tolist()
    return Subset(dataset, indices)


def get_dataloader(dataset, batch_size: int = 128, shuffle: bool = True,
                   num_workers: int = 4, pin_memory: bool = None,
                   persistent_workers: bool = False,
                   prefetch_factor: int = None) -> DataLoader:
    if pin_memory is None:
        pin_memory = torch.cuda.is_available()

    kwargs = dict(
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    if num_workers > 0:
        kwargs["persistent_workers"] = persistent_workers
        if prefetch_factor is not None:
            kwargs["prefetch_factor"] = prefetch_factor

    return DataLoader(dataset, **kwargs)
