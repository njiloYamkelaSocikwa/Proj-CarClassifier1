from torch.utils.data import DataLoader

class BatchLoaderBuilder:
    def __init__(self, batch_size=32, num_workers=2):
        self.batch_size = batch_size
        self.num_workers = num_workers

    def build(self, train_data, val_data, test_data):
        train_loader = DataLoader(
            train_data,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers
        )
        val_loader = DataLoader(
            val_data,
            batch_size=self.batch_size, 
            shuffle=False,
            num_workers=self.num_workers
        )
        test_loader = DataLoader(
            test_data,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers
        )

        return train_loader, val_loader, test_loader