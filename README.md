# Vehicle Classifier

An image classifier that sorts vehicle photos into 7 categories using a fine-tuned ResNet18:

- Big Truck
- City Car
- Multi Purpose Vehicle
- Sedan
- Sport Utility Vehicle
- Truck
- Van

## Project structure

```
Proj-CarClassifier1/
├── vehicle-data/          # training images, one subfolder per class
├── output/                 # saved model checkpoints, history, plots
├── notebook.ipynb          # write-up and findings
└── src/
    ├── data_splitter.py    # DataSplitter — splits raw images into train/val/test
    ├── batch_loader.py     # BatchLoaderBuilder — wraps splits into DataLoaders
    ├── transform_subset.py # TransformSubset — applies per-split transforms
    ├── model_builder.py    # ModelBuilder — builds the ResNet18 model
    ├── trainer.py           # Trainer — training loop, early stopping, checkpointing
    ├── inference.py         # single-image prediction helpers
    ├── plot.py              # confusion matrix + history plotting
    └── test.py              # CLI entry point for running the pipeline (see below)
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install torch torchvision scikit-learn matplotlib seaborn pillow tqdm
```

(Use the CUDA-specific PyTorch install command from [pytorch.org](https://pytorch.org/get-started/locally/) if you have a GPU.)

## Running tests

All commands run from inside `src/`:

```bash
cd src
python test.py <test_name> [args...]
```

Available tests: `trainer`, `history_plot`, `confusion_matrix`, `single_image`

---

### `trainer`

Trains the model and saves the best checkpoint based on validation accuracy.

```bash
python test.py trainer <data_path> <epochs> <batch_size> <num_workers> <lr> <save_path>
```

| Arg | Description | Example |
|---|---|---|
| `data_path` | Path to the root folder of class subfolders | `../vehicle-data` |
| `epochs` | Max number of epochs to train | `20` |
| `batch_size` | Batch size for train/val/test loaders | `32` |
| `num_workers` | Number of DataLoader worker processes | `12` |
| `lr` | Learning rate for the Adam optimizer | `0.001` |
| `save_path` | Where to save the best model checkpoint (`.pth`) | `../output/best_model_new.pth` |

**Example:**
```bash
python test.py trainer ../vehicle-data 20 32 12 0.001 ../output/best_model_new.pth
```

---

### `history_plot`

Loads a saved model-specific history file and produces a loss/accuracy plot.

```bash
python test.py history_plot <history_json_path> <output_image_path>
```

| Arg | Description | Example |
|---|---|---|
| `history_json_path` | Path to the saved training history | `../output/best_model_new_history.json` |
| `output_image_path` | Where to save the resulting plot | `../output/training_curves.png` |

**Example:**
```bash
python test.py history_plot ../output/best_model_new_history.json ../output/training_curves.png
```

By default, the trainer writes the history file next to the checkpoint using the checkpoint stem, for example `../output/best_model_new_history.json` for `../output/best_model_new.pth`.

---

### `confusion_matrix`

Loads a trained model checkpoint, runs it on the test split, and displays/saves a confusion matrix.

```bash
python test.py confusion_matrix <data_path> <checkpoint_path> <batch_size> <num_workers>
```

| Arg | Description | Example |
|---|---|---|
| `data_path` | Path to the root folder of class subfolders (used to rebuild the same split) | `../vehicle-data` |
| `checkpoint_path` | Path to the saved model weights | `../output/best_model_new.pth` |
| `batch_size` | Batch size for the test loader | `32` |
| `num_workers` | Number of DataLoader worker processes | `12` |

**Example:**
```bash
python test.py confusion_matrix ../vehicle-data ../output/best_model_new.pth 32 12
```

---

### `single_image`

Runs inference on one or more individual images and prints the predicted class with confidence, plus the full per-class probability breakdown.

```bash
python test.py single_image <data_path> <checkpoint_path> <image_path> [<image_path2> ...]
```

| Arg | Description | Example |
|---|---|---|
| `data_path` | Path to the root folder of class subfolders (used only to recover class names/order) | `../vehicle-data` |
| `checkpoint_path` | Path to the saved model weights | `../output/best_model_new.pth` |
| `image_path...` | One or more image paths to classify | `./test2.png ./test3.png` |

**Example:**
```bash
python test.py single_image ../vehicle-data ../output/best_model_new.pth ./test2.png ./test3.png
```

---

## Notes

- All `data_path` arguments re-run `DataSplitter.split_data()` to recover the exact class name → index mapping used during training (same seed, same split ratios) — this does **not** retrain anything, it just rebuilds the file listing.
- Training saves `output/training_log.json` plus a model-specific history file such as `output/best_model_new_history.json`, so you can reuse the run metadata and curve data later.
- Run these commands from inside `src/`, since imports and default relative paths (e.g. `../output/`, `../vehicle-data`) assume that working directory.
- Known limitation: the model performs well on held-out test data from the same source distribution as training, but accuracy drops on out-of-distribution images (e.g. random photos from a Google search) — see `notebook.ipynb` for discussion.