import torch
from torch.utils.data import random_split, Dataset
from torchvision import datasets, transforms


class TransformSubset(Dataset):
    """Wraps a Subset to apply a specific transform (train vs eval)."""

    def __init__(self, subset, transform):
        self.subset = subset
        self.transform = transform

    def __getitem__(self, idx):
        x, y = self.subset[idx]
        return self.transform(x), y

    def __len__(self):
        return len(self.subset)


class DataLoaderBuilder:
    def __init__(self):
        self.train_transform = transforms.Compose([
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            ),
        ])

        self.eval_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            ),
        ])

    def split_data(self, data_path, split=(0.75, 0.15, 0.10), seed=42):
        # Load without a transform — applied per-split below
        full_dataset = datasets.ImageFolder(data_path)

        train_size = int(split[0] * len(full_dataset))
        val_size = int(split[1] * len(full_dataset))
        test_size = len(full_dataset) - train_size - val_size

        generator = torch.Generator().manual_seed(seed)
        train_subset, val_subset, test_subset = random_split(
            full_dataset,
            [train_size, val_size, test_size],
            generator=generator
        )

        train_data = TransformSubset(train_subset, self.train_transform)
        val_data = TransformSubset(val_subset, self.eval_transform)
        test_data = TransformSubset(test_subset, self.eval_transform)

        return train_data, val_data, test_data