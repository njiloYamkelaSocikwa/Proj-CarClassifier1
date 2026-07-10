from data_loader import DataLoaderBuilder
from utils.my_utils import show_images_grid, check_driver


import time
print("Importing torch (test)")
start = time.perf_counter()
import torch
print(f"{time.perf_counter() - start:.6f}s")

loader = DataLoaderBuilder()
print("Data Loader Built")
train_data, val_data, test_data = loader.split_data("../vehicle-data")

# show_images_grid(
#     {"Train": train_data, "Validation": val_data, "Test": test_data},
#     n=5,
#     class_names=loader.class_names
# )


check_driver()

from model_builder import ModelBuilder
print("Bulding model...")
builder = ModelBuilder(num_classes=7, device=torch.device("cuda"))
model = builder.build_resnet18(pretrained=True, freeze_backbone=False)
