import sys
import time
import torch

from data_splitter import DataSplitter
from model_builder import ModelBuilder
from batch_loader import BatchLoaderBuilder
from trainer import Trainer

# Usage: python test_num_workers.py <data_path> <batch_size> <worker_counts_comma_separated>
# Example: python test_num_workers.py ../vehicle-data 32 0,2,4,6,8

data_path = sys.argv[1]
batch_size = int(sys.argv[2])
worker_counts = [int(w) for w in sys.argv[3].split(",")]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Splitting data...")
splitter = DataSplitter()
train_data, val_data, test_data = splitter.split_data(data_path)

results = []

for num_workers in worker_counts:
    print(f"\n--- Testing num_workers={num_workers} ---")

    # Fresh model each time so timing isn't affected by an already-warmed-up model
    builder = ModelBuilder(num_classes=len(splitter.class_names), device=device)
    model = builder.build_resnet18(pretrained=True, freeze_backbone=False)

    batcher = BatchLoaderBuilder(batch_size=batch_size, num_workers=num_workers)
    train_loader, val_loader, test_loader = batcher.build(train_data, val_data, test_data)

    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        lr=0.001
    )

    start = time.perf_counter()
    train_loss, train_acc = trainer.train_one_epoch()
    duration = time.perf_counter() - start

    print(f"num_workers={num_workers} | Time: {duration:.2f}s | "
          f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}")

    results.append({
        "num_workers": num_workers,
        "duration_sec": round(duration, 2),
        "train_loss": round(train_loss, 4),
        "train_acc": round(train_acc, 4),
    })

print("\n=== Summary ===")
print(f"{'num_workers':<12} {'time (s)':<10}")
for r in results:
    print(f"{r['num_workers']:<12} {r['duration_sec']:<10}")

best = min(results, key=lambda r: r["duration_sec"])
print(f"\nFastest: num_workers={best['num_workers']} ({best['duration_sec']}s)")