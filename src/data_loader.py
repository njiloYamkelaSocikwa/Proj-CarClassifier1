
import time
print("Importing torch (data_loader)")
start = time.perf_counter()
import torch
print(f"{time.perf_counter() - start:.2f}s")


from torch.utils.data import random_split

print("Importing torchvision (data_loader)")
start = time.perf_counter()
from torchvision import datasets, transforms
print(f"{time.perf_counter() - start:.2f}s")

from transform_subset import TransformSubset


class DataLoaderBuilder:
    def __init__(self):
        self.train_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            ),
        ])

        self.eval_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            ),
        ])

        self.class_names = None  # populated after split_data() is called

    def split_data(self, data_path, split=(0.75, 0.15, 0.10), seed=42):
        full_dataset = datasets.ImageFolder(data_path)
        self.class_names = full_dataset.classes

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