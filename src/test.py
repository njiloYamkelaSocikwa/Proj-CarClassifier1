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

# # show_images_grid(
# #     {"Train": train_data, "Validation": val_data, "Test": test_data},
# #     n=5,
# #     class_names=loader.class_names
# # )


# check_driver()

from model_builder import ModelBuilder
print("Bulding model...")
builder = ModelBuilder(num_classes=7, device=torch.device("cuda"))
model = builder.build_resnet18(pretrained=True, freeze_backbone=False)

# print("Loading data...")
from src.batch_loader_builder import BatchLoaderBuilder

batcher = BatchLoaderBuilder(batch_size=32, num_workers=0)
train_loader, val_loader, test_loader = batcher.build(train_data, val_data, test_data)


# print("Data loaded!")

# from trainer import Trainer

# print("Starting model training...")>reload

# trainer = Trainer(
#     model=model,
#     train_loader=train_loader,
#     val_loader=val_loader,
#     device=torch.device("cuda"),
#     lr=0.001
# )

# history = trainer.fit(epochs=20, save_path="best_model.pth")

# import json

# with open("history.json", "w") as f:
#     json.dump(trainer.history, f, indent=2)

model.load_state_dict(torch.load("../output/best_model.pth"))
model.eval()

from plot import compute_confusion_matrix

compute_confusion_matrix(model, test_loader, torch.device("cuda"), loader)