import torch
import matplotlib.pyplot as plt

def show_images_grid(datasets_dict, n=10, class_names=None):
    """
    datasets_dict: dict like {"Train": train_data, "Validation": val_data, "Test": test_data}
    """
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

    n_rows = len(datasets_dict)
    fig, axes = plt.subplots(n_rows, n, figsize=(n * 2, n_rows * 2.2))

    for row, (title, dataset) in enumerate(datasets_dict.items()):
        for col in range(n):
            img, label = dataset[col]
            img = img * std + mean
            img = img.permute(1, 2, 0)
            img = img.clamp(0, 1)

            label_text = class_names[label] if class_names else str(label)

            ax = axes[row, col]
            ax.imshow(img)
            ax.set_title(label_text, fontsize=8)
            ax.axis("off")

            if col == 0:
                ax.text(-0.3, 0.5, title, transform=ax.transAxes,
                         fontsize=11, fontweight="bold",
                         va="center", ha="right", rotation=90)

    plt.tight_layout()
    plt.show()

def print_metrics(splitter, y_true, y_pred):
    from sklearn.metrics import accuracy_score, classification_report

    classes = splitter.class_names

    acc = accuracy_score(y_true, y_pred)
    print(f"\nOverall Test Accuracy: {acc:.4f}\n")

    print(classification_report(y_true, y_pred, target_names=classes))



def check_driver():
    print(f"Cuda available: {torch.cuda.is_available()}")
    print(f"Cuda version {torch.version.cuda}")