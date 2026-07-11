import matplotlib.pyplot as plt


def plot_history(history, save_path=None):
    epochs = range(1, len(history["train_loss"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(epochs, history["train_loss"], label="Train Loss")
    axes[0].plot(epochs, history["val_loss"], label="Val Loss")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()

    axes[1].plot(epochs, history["train_acc"], label="Train Acc")
    axes[1].plot(epochs, history["val_acc"], label="Val Acc")
    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Plot saved to {save_path}")

    plt.show()

import torch
def compute_confusion_matrix(model, test_loader, device, loader):
    from sklearn.metrics import confusion_matrix
    import pandas as pd
    import seaborn as sn
    import numpy as np
    print("Successful import - compute_confusion_matric")

    model.eval()  # important — same reason as validate_one_epoch, disables dropout etc.

    y_pred = []
    y_true = []

    with torch.no_grad():  # no gradients needed for inference, saves memory/speed
        for inputs, labels in test_loader:
            inputs = inputs.to(device)

            outputs = model(inputs)
            preds = torch.max(outputs, 1)[1]  # no need for exp() — argmax alone gives the predicted class

            y_pred.extend(preds.cpu().numpy())
            y_true.extend(labels.numpy())

    classes = loader.class_names  # your 7 vehicle classes, already stored from split_data()

    cf_matrix = confusion_matrix(y_true, y_pred)
    df_cm = pd.DataFrame(
        cf_matrix / np.sum(cf_matrix, axis=1)[:, None],
        index=classes,
        columns=classes
    )

    plt.figure(figsize=(10, 7))
    sn.heatmap(df_cm, annot=True, fmt=".2f", cmap="Blues")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion Matrix (row-normalized)")
    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=150, bbox_inches="tight")
    plt.show()



# import json

# with open("../output/history.json") as f:
#     history = json.load(f)
# plot_history(history)