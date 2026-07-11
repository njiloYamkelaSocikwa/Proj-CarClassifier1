print("Importing Data Splitter")
from src.data_splitter import DataSplitter

print("Import utilities")
from utils.my_utils import show_images_grid, check_driver
import torch

print("Test: Checking driver...")
check_driver()
print("\n")


print("")
splitter = DataSplitter()
print("Data Loader Built")
train_data, val_data, test_data = splitter.split_data("../vehicle-data")

show_images_grid(
    {"Train": train_data, "Validation": val_data, "Test": test_data},
    n=5,
    class_names=splitter.class_names
)



print("Bulding model...")
from model_builder import ModelBuilder
builder = ModelBuilder(num_classes=7, device=torch.device("cuda"))
model = builder.build_resnet18(pretrained=True, freeze_backbone=False)

print("Loading data...")
from src.batch_loader import BatchLoaderBuilder

batcher = BatchLoaderBuilder(batch_size=32, num_workers=2)
train_loader, val_loader, test_loader = batcher.build(train_data, val_data, test_data)

print("Data loaded and Batches completed!")

print("Loading training...")
from trainer import Trainer

trainer = Trainer(
    model=model,
    train_loader=train_loader,
    val_loader=val_loader,
    device=torch.device("cuda"),
    lr=0.001
)

# Test Training
history = trainer.fit(epochs=5, save_path="best_model.pth")

import json

with open("history_test.json", "w") as f:
    json.dump(trainer.history, f, indent=2)

model.load_state_dict(torch.load("../output/best_model.pth"))
model.eval()

from plot import compute_confusion_matrix

compute_confusion_matrix(model, test_loader, torch.device("cuda"), splitter)