import torch
from tqdm import tqdm

import time
import json
from datetime import datetime
from pathlib import Path

class Trainer:
    def __init__(self, model, train_loader, val_loader, device, lr=0.001):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device

        self.criterion = torch.nn.CrossEntropyLoss()
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)

        self.history = {
            "train_loss": [],
            "train_acc": [],
            "val_loss": [],
            "val_acc": []
        }

    def train_one_epoch(self):
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels in tqdm(self.train_loader, desc="Training", leave=False):
            images, labels = images.to(self.device), labels.to(self.device)

            self.optimizer.zero_grad()
            outputs = self.model(images)
            loss = self.criterion(outputs, labels)
            loss.backward()
            self.optimizer.step()

            running_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs, 1)
            correct += (predicted == labels).sum().item()
            total += labels.size(0)

        epoch_loss = running_loss / total
        epoch_acc = correct / total
        return epoch_loss, epoch_acc

    def validate_one_epoch(self):
        self.model.eval()
        running_loss = 0.0
        correct = 0
        total = 0

        with torch.no_grad():
            for images, labels in tqdm(self.val_loader, desc="Validating", leave=False):
                images, labels = images.to(self.device), labels.to(self.device)

                outputs = self.model(images)
                loss = self.criterion(outputs, labels)

                running_loss += loss.item() * images.size(0)
                _, predicted = torch.max(outputs, 1)
                correct += (predicted == labels).sum().item()
                total += labels.size(0)

        epoch_loss = running_loss / total
        epoch_acc = correct / total
        return epoch_loss, epoch_acc


    def fit(self, epochs=10, save_path=None, patience=5, min_delta=0.0,
            lr=None, batch_size=None, num_workers=None, log_path="../output/training_log.json",
            history_path="../output/history.json"):

        if history_path == "../output/history.json" and save_path:
            save_path_obj = Path(save_path)
            history_path = str(save_path_obj.with_name(f"{save_path_obj.stem}_history.json"))

        start_time = time.perf_counter()
        start_timestamp = datetime.now().isoformat()

        best_val_acc = 0.0
        best_val_loss = float("inf")
        epochs_without_improvement = 0
        stopped_epoch = epochs  # updated if early stopping triggers

        for epoch in range(1, epochs + 1):
            train_loss, train_acc = self.train_one_epoch()
            val_loss, val_acc = self.validate_one_epoch()

            self.history["train_loss"].append(train_loss)
            self.history["train_acc"].append(train_acc)
            self.history["val_loss"].append(val_loss)
            self.history["val_acc"].append(val_acc)

            print(f"Epoch {epoch}/{epochs} | "
                f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f} | "
                f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")

            if save_path and val_acc > best_val_acc:
                best_val_acc = val_acc
                torch.save(self.model.state_dict(), save_path)
                print(f"New best model saved (val_acc={val_acc:.4f})")

            if val_loss < (best_val_loss - min_delta):
                best_val_loss = val_loss
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
                print(f"No improvement in val_loss for {epochs_without_improvement} epoch(s)")

            if epochs_without_improvement >= patience:
                print(f"Early stopping triggered at epoch {epoch} "
                    f"(no val_loss improvement for {patience} epochs)")
                stopped_epoch = epoch
                break

        duration_sec = time.perf_counter() - start_time

        log_entry = {
            "timestamp": start_timestamp,
            "duration_sec": round(duration_sec, 2),
            "duration_min": round(duration_sec / 60, 2),
            "params": {
                "epochs_requested": epochs,
                "epochs_run": stopped_epoch,
                "batch_size": batch_size,
                "num_workers": num_workers,
                "lr": lr,
                "patience": patience,
                "min_delta": min_delta,
            },
            "results": {
                "best_val_acc": round(best_val_acc, 4),
                "best_val_loss": round(best_val_loss, 4),
                "final_train_acc": round(self.history["train_acc"][-1], 4),
                "final_train_loss": round(self.history["train_loss"][-1], 4),
            },
            "save_path": save_path,
        }

        print(f"\nTraining finished in {log_entry['duration_min']} min "
            f"({log_entry['duration_sec']}s)")
        print(f"Best val_acc: {best_val_acc:.4f} | Best val_loss: {best_val_loss:.4f}")

        if log_path:
            self._append_log(log_entry, log_path)

        if history_path:
            self._save_history(history_path)

        return self.history


    def _append_log(self, entry, log_path):
        try:
            with open(log_path) as f:
                logs = json.load(f)
        except (FileNotFoundError, json.JSONDecodeError):
            logs = []

        logs.append(entry)

        with open(log_path, "w") as f:
            json.dump(logs, f, indent=2)

        print(f"Run logged to {log_path}")

    def _save_history(self, history_path):
        with open(history_path, "w") as f:
            json.dump(self.history, f, indent=2)

        print(f"History saved to {history_path}")