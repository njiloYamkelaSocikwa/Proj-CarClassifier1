print("Running test.py...")

print("Importing modules...")
import sys
import json
import torch

from data_splitter import DataSplitter
from model_builder import ModelBuilder
from batch_loader import BatchLoaderBuilder
from trainer import Trainer
from plot import compute_confusion_matrix, plot_history
from inference import load_model, get_eval_transform, predict_image
print("Modules Imported...")

def run_trainer(args):
    # args: <data_path> <epochs> <batch_size> <num_workers> <lr> <save_path>
    data_path = args[0]
    epochs = int(args[1])
    batch_size = int(args[2])
    num_workers = int(args[3])
    lr = float(args[4])
    save_path = args[5]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("Splitting data...")
    splitter = DataSplitter()
    train_data, val_data, test_data = splitter.split_data(data_path)

    print("Building model...")
    builder = ModelBuilder(num_classes=len(splitter.class_names), device=device)
    model = builder.build_resnet18(pretrained=True, freeze_backbone=False)

    print("Building batches...")
    batcher = BatchLoaderBuilder(batch_size=batch_size, num_workers=num_workers)
    train_loader, val_loader, test_loader = batcher.build(train_data, val_data, test_data)

    print("Training...")
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        lr=lr
    )

    history = trainer.fit(
        epochs=epochs,
        save_path=save_path,
        patience=5,
        min_delta=0.0,
        lr=lr,
        batch_size=batch_size,
        num_workers=num_workers
    )
    print("Training complete. Best model saved to:", save_path)

    return model, history, splitter


def run_history_plot(args):
    # args: <history_json_path> <output_image_path>
    history_path = args[0]
    output_path = args[1]

    with open(history_path) as f:
        history = json.load(f)

    plot_history(history, output_path)
    print("Plot saved to:", output_path)


def run_confusion_matrix(args):
    # args: <data_path> <checkpoint_path> <batch_size> <num_workers>
    data_path = args[0]
    checkpoint_path = args[1]
    batch_size = int(args[2])
    num_workers = int(args[3])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("Splitting data...")
    splitter = DataSplitter()
    train_data, val_data, test_data = splitter.split_data(data_path)

    print("Building batches...")
    batcher = BatchLoaderBuilder(batch_size=batch_size, num_workers=num_workers)
    train_loader, val_loader, test_loader = batcher.build(train_data, val_data, test_data)

    print("Loading model...")
    builder = ModelBuilder(num_classes=len(splitter.class_names), device=device)
    model = builder.build_resnet18(pretrained=True, freeze_backbone=False)
    model.load_state_dict(torch.load(checkpoint_path))
    model.eval()

    print("Computing confusion matrix...")
    compute_confusion_matrix(model, test_loader, device, splitter)

    return model, splitter


def run_single_image(args):
    # args: <data_path> <checkpoint_path> <image_path> [<image_path2> ...]
    data_path = args[0]
    checkpoint_path = args[1]
    image_paths = args[2:]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("Getting class names...")
    splitter = DataSplitter()
    splitter.split_data(data_path)
    class_names = splitter.class_names

    print("Loading model...")
    model = load_model(checkpoint_path, num_classes=len(class_names), device=device)
    eval_transform = get_eval_transform()

    for path in image_paths:
        predicted, confidence, probs = predict_image(path, model, class_names, device, eval_transform)
        print(f"\n{path}")
        print(f"Predicted: {predicted} ({confidence:.2%})")
        for name, p in zip(class_names, probs):
            print(f"  {name}: {p:.2%}")


TESTS = {
    "trainer": run_trainer,
    "history_plot": run_history_plot,
    "confusion_matrix": run_confusion_matrix,
    "single_image": run_single_image,
}


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in TESTS:
        print("Usage: python test.py <test_name> [args...]")
        print("Available tests:", ", ".join(TESTS.keys()))
        sys.exit(1)

    

    test_name = sys.argv[1]
    test_args = sys.argv[2:]
    TESTS[test_name](test_args)