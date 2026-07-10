from torch.utils.data import Dataset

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