"""
Car Damage Detection System - Training Pipeline
Trains CarDamageNet on the 6-class dataset and evaluates performance.
"""

import os
import sys
import json
import time
from typing import Dict, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
import numpy as np

# Ensure models module can be imported
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from models.model import CarDamageNet, get_model


def get_data_transforms(img_size: int = 160) -> Tuple[transforms.Compose, transforms.Compose]:
    train_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=10),
        transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    val_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    return train_transform, val_transform


class TransformDataset(torch.utils.data.Dataset):
    """Wraps a Subset with a specific transform."""
    def __init__(self, subset: Subset, transform):
        self.subset = subset
        self.transform = transform

    def __getitem__(self, index):
        x, y = self.subset[index]
        if self.transform is not None:
            x = self.transform(x)
        return x, y

    def __len__(self):
        return len(self.subset)


def load_dataset(dataset_dir: str = "dataset", val_split: float = 0.2, seed: int = 42, img_size: int = 160):
    train_transform, val_transform = get_data_transforms(img_size)

    # Base dataset without transform for raw PIL loading
    base_dataset = datasets.ImageFolder(root=dataset_dir, transform=None)
    classes = base_dataset.classes
    print(f"Dataset classes ({len(classes)}): {classes}")
    print(f"Total images: {len(base_dataset)}")

    # Stratified split by class
    indices = list(range(len(base_dataset)))
    targets = base_dataset.targets

    train_indices = []
    val_indices = []

    np.random.seed(seed)
    for class_idx in range(len(classes)):
        class_items = [idx for idx in indices if targets[idx] == class_idx]
        np.random.shuffle(class_items)
        n_val = int(len(class_items) * val_split)
        val_indices.extend(class_items[:n_val])
        train_indices.extend(class_items[n_val:])

    train_subset = Subset(base_dataset, train_indices)
    val_subset = Subset(base_dataset, val_indices)

    train_ds = TransformDataset(train_subset, train_transform)
    val_ds = TransformDataset(val_subset, val_transform)

    print(f"Split: {len(train_ds)} train images, {len(val_ds)} validation images")
    return train_ds, val_ds, classes


def train_epoch(model: nn.Module, loader: DataLoader, criterion: nn.Module, optimizer: torch.optim.Optimizer, device: torch.device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        _, preds = torch.max(outputs, 1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    epoch_loss = running_loss / total
    epoch_acc = (correct / total) * 100.0
    return epoch_loss, epoch_acc


def evaluate(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device, num_classes: int = 6):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    all_preds = []
    all_targets = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)
            _, preds = torch.max(outputs, 1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

            all_preds.extend(preds.cpu().numpy().tolist())
            all_targets.extend(labels.cpu().numpy().tolist())

    epoch_loss = running_loss / total
    epoch_acc = (correct / total) * 100.0

    # Confusion matrix
    cm = np.zeros((num_classes, num_classes), dtype=int)
    for p, t in zip(all_preds, all_targets):
        cm[t][p] += 1

    # Per-class metrics
    per_class = {}
    for c in range(num_classes):
        tp = cm[c][c]
        fp = cm[:, c].sum() - tp
        fn = cm[c, :].sum() - tp
        precision = (tp / (tp + fp)) * 100.0 if (tp + fp) > 0 else 0.0
        recall = (tp / (tp + fn)) * 100.0 if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        per_class[c] = {
            "tp": int(tp),
            "fp": int(fp),
            "fn": int(fn),
            "precision": round(precision, 2),
            "recall": round(recall, 2),
            "f1": round(f1, 2),
            "support": int(cm[c, :].sum())
        }

    return epoch_loss, epoch_acc, cm, per_class


def run_training(
    dataset_dir: str = "dataset",
    output_dir: str = "models",
    epochs: int = 10,
    batch_size: int = 32,
    lr: float = 1e-3,
    img_size: int = 160
) -> Dict:
    os.makedirs(output_dir, exist_ok=True)
    device = torch.device("cpu")  # CPU is deterministic and rapid on Apple Silicon
    print(f"Using device for training: {device}")

    train_ds, val_ds, classes = load_dataset(dataset_dir=dataset_dir, img_size=img_size)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    model = get_model(num_classes=len(classes)).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    best_val_acc = 0.0
    best_epoch = 0
    best_cm = None
    best_per_class = None
    history = []

    model_save_path = os.path.join(output_dir, "car_damage_model.pth")
    metrics_save_path = os.path.join(output_dir, "model_metrics.json")

    print(f"\nStarting training for {epochs} epochs...")
    start_time = time.time()

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc, cm, per_class = evaluate(model, val_loader, criterion, device, num_classes=len(classes))
        scheduler.step()
        epoch_time = time.time() - t0

        history.append({
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "train_acc": round(train_acc, 2),
            "val_loss": round(val_loss, 4),
            "val_acc": round(val_acc, 2),
            "time_sec": round(epoch_time, 2)
        })

        is_best = val_acc > best_val_acc
        mark = " * [BEST]" if is_best else ""
        print(f"Epoch [{epoch:02d}/{epochs:02d}] "
              f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}% | "
              f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}% | "
              f"Time: {epoch_time:.1f}s{mark}")

        if is_best:
            best_val_acc = val_acc
            best_epoch = epoch
            best_cm = cm
            best_per_class = per_class

            # Save model checkpoint
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "classes": classes,
                "val_acc": val_acc,
                "img_size": img_size,
                "architecture": "CarDamageNet"
            }, model_save_path)

    total_training_time = time.time() - start_time
    print(f"\nTraining completed in {total_training_time:.1f}s!")
    print(f"Best Validation Accuracy: {best_val_acc:.2f}% at epoch {best_epoch}")

    # Build metrics report
    class_metrics = {}
    for idx, cname in enumerate(classes):
        m = best_per_class[idx]
        class_metrics[cname] = {
            "label": CarDamageNet.CLASS_LABELS.get(cname, cname),
            "precision": m["precision"],
            "recall": m["recall"],
            "f1": m["f1"],
            "support": m["support"]
        }

    metrics_report = {
        "status": "trained",
        "best_epoch": best_epoch,
        "total_epochs": epochs,
        "best_val_accuracy": round(best_val_acc, 2),
        "total_training_time_sec": round(total_training_time, 2),
        "dataset_classes": classes,
        "class_labels": CarDamageNet.CLASS_LABELS,
        "per_class_metrics": class_metrics,
        "confusion_matrix": best_cm.tolist() if best_cm is not None else [],
        "training_history": history
    }

    with open(metrics_save_path, "w") as f:
        json.dump(metrics_report, f, indent=2)

    print(f"Model saved to: {model_save_path}")
    print(f"Metrics saved to: {metrics_save_path}")
    return metrics_report


if __name__ == "__main__":
    run_training(epochs=10, batch_size=32, lr=1e-3, img_size=160)
